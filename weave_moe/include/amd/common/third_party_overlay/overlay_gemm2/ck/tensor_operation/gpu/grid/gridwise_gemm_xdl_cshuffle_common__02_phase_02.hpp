            constexpr auto b_lds_block_desc_permuted = transform_tensor_descriptor(
                b_lds_block_desc,
                make_tuple(
                    make_pass_through_transform(Number<KThreadWrite / kfold / KThreadReadPerm>{}),
                    make_pass_through_transform(Number<K0PerThreadWrite>{}),
                    make_xor_with_modulo_transform(
                        make_tuple(Number<KThreadReadPerm * N1>{}, Number<kfold * N0 / npair>{})),
                    make_pass_through_transform(Number<npair>{}),
                    make_pass_through_transform(BK1Number)),
                make_tuple(
                    Sequence<0>{}, Sequence<1>{}, Sequence<2, 3>{}, Sequence<4>{}, Sequence<5>{}),
                make_tuple(
                    Sequence<0>{}, Sequence<1>{}, Sequence<2, 3>{}, Sequence<4>{}, Sequence<5>{}));

            constexpr auto b_lds_block_desc_unmerged = transform_tensor_descriptor(
                b_lds_block_desc_permuted,
                make_tuple(
                    make_pass_through_transform(Number<KThreadWrite / kfold / KThreadReadPerm>{}),
                    make_pass_through_transform(Number<K0PerThreadWrite>{}),
                    make_unmerge_transform(make_tuple(Number<KThreadReadPerm>{}, Number<N1>{})),
                    make_unmerge_transform(make_tuple(Number<kfold>{}, Number<N0 / npair>{})),
                    make_pass_through_transform(Number<npair>{}),
                    make_pass_through_transform(BK1Number)),
                make_tuple(Sequence<0>{},
                           Sequence<1>{},
                           Sequence<2>{},
                           Sequence<3>{},
                           Sequence<4>{},
                           Sequence<5>{}),
                make_tuple(Sequence<1>{},
                           Sequence<2>{},
                           Sequence<0, 3>{},
                           Sequence<4, 5>{},
                           Sequence<6>{},
                           Sequence<7>{}));

            constexpr auto b_lds_block_desc_bk0_n_bk1 = transform_tensor_descriptor(
                b_lds_block_desc_unmerged,
                make_tuple(make_merge_transform_v3_division_mod(
                               make_tuple(Number<KThreadReadPerm>{},
                                          Number<KThreadWrite / kfold / KThreadReadPerm>{},
                                          Number<kfold>{},
                                          Number<K0PerThreadWrite>{})),
                           make_merge_transform_v3_division_mod(
                               make_tuple(Number<N0 / npair>{}, Number<npair>{}, Number<N1>{})),
                           make_pass_through_transform(BK1Number)),
                make_tuple(Sequence<0, 1, 4, 2>{}, Sequence<5, 6, 3>{}, Sequence<7>{}),
                make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}));

            return b_lds_block_desc_bk0_n_bk1;
        }
    }

    template <typename DeviceArch>
    __device__ __host__ static constexpr auto
    GetCShuffleBlockDescriptor_MBlock_MPerBlock_NBlock_NPerBlock(DeviceArch)
    {
        constexpr index_t MWave = MPerBlock / (MXdlPerWave * MPerXdl);
        constexpr index_t NWave = NPerBlock / (NXdlPerWave * NPerXdl);

        constexpr auto c_shuffle_block_desc_mblock_mperblock_nblock_nperblock =
            make_naive_tensor_descriptor_packed(
                make_tuple(I1,
                           Number<CShuffleMXdlPerWavePerShuffle * MWave * MPerXdl>{},
                           I1,
                           Number<CShuffleNXdlPerWavePerShuffle * NWave * NPerXdl>{}));

        return c_shuffle_block_desc_mblock_mperblock_nblock_nperblock;
    }

    template <typename DeviceArch>
    __host__ __device__ static constexpr auto
    GetCBlockDescriptor_MBlock_NXdlPerWave_MWaveMPerXdl_NBlock_NXdlPerWave_NWaveNPerXdl(DeviceArch)
    {
        constexpr index_t MWave = MPerBlock / (MXdlPerWave * MPerXdl);
        constexpr index_t NWave = NPerBlock / (NXdlPerWave * NPerXdl);

        constexpr auto
            c_block_desc_mblock_mxdlperwave_mwavemperxdl_nblock_nxdlperwave_nwavenperxdl =
                make_naive_tensor_descriptor_packed(
                    make_tuple(I1,
                               Number<CShuffleMXdlPerWavePerShuffle>{},
                               Number<MWave * MPerXdl>{},
                               I1,
                               Number<CShuffleNXdlPerWavePerShuffle>{},
                               Number<NWave * NPerXdl>{}));

        return c_block_desc_mblock_mxdlperwave_mwavemperxdl_nblock_nxdlperwave_nwavenperxdl;
    }

    template <typename ABlockDescriptor_AK0PerBlock_MPerBlock_AK1>
    __host__ __device__ static constexpr auto GetABlockDescriptor_AKB_AK0PerBlock_MPerBlock_AK1(
        const ABlockDescriptor_AK0PerBlock_MPerBlock_AK1&)
    {
        return transform_tensor_descriptor(
            ABlockDescriptor_AK0PerBlock_MPerBlock_AK1{},
            make_tuple(make_unmerge_transform(make_tuple(I1, AK0Number)),
                       make_pass_through_transform(Number<MPerBlock>{}),
                       make_pass_through_transform(AK1Number)),
            make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}),
            make_tuple(Sequence<0, 1>{}, Sequence<2>{}, Sequence<3>{}));
    }

    template <typename BBlockDescriptor_BK0PerBlock_NPerBlock_BK1>
    __host__ __device__ static constexpr auto GetBBlockDescriptor_BKB_BK0PerBlock_NPerBlock_BK1(
        const BBlockDescriptor_BK0PerBlock_NPerBlock_BK1&)
    {
        return transform_tensor_descriptor(
            BBlockDescriptor_BK0PerBlock_NPerBlock_BK1{},
            make_tuple(make_unmerge_transform(make_tuple(I1, BK0Number)),
                       make_pass_through_transform(Number<NPerBlock>{}),
                       make_pass_through_transform(BK1Number)),
            make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}),
            make_tuple(Sequence<0, 1>{}, Sequence<2>{}, Sequence<3>{}));
    }

    __host__ __device__ static constexpr auto
    GetCBlockDescriptor_MShuffle_MPerShuffle_NShuffle_NPerShuffle()
    {
        constexpr index_t MWave = MPerBlock / (MXdlPerWave * MPerXdl);
        constexpr index_t NWave = NPerBlock / (NXdlPerWave * NPerXdl);

        return make_naive_tensor_descriptor_packed(
            make_tuple(Number<MXdlPerWave / CShuffleMXdlPerWavePerShuffle>{},
                       Number<CShuffleMXdlPerWavePerShuffle * MWave * MPerXdl>{},
                       Number<NXdlPerWave / CShuffleNXdlPerWavePerShuffle>{},
                       Number<CShuffleNXdlPerWavePerShuffle * NWave * NPerXdl>{}));
    }

    template <bool BPreshuffle = false, index_t NumLdsBuffer = 1, typename DeviceArch>
    __device__ __host__ static constexpr index_t GetSharedMemoryNumberOfByte(DeviceArch)
    {
        // LDS allocation for A and B: be careful of alignment
        constexpr auto a_block_desc_ak0_m_ak1 =
            GetABlockDescriptor_AK0PerBlock_MPerBlock_AK1(DeviceArch{});
        constexpr auto b_block_desc_bk0_n_bk1 =
            GetBBlockDescriptor_BK0PerBlock_NPerBlock_BK1(DeviceArch{});

        // lds max alignment
        constexpr auto max_lds_align = math::lcm(AK1Number, BK1Number);

        constexpr auto a_block_space_size_aligned = math::integer_least_multiple(
            a_block_desc_ak0_m_ak1.GetElementSpaceSize(), max_lds_align);

        constexpr auto b_block_space_size_aligned =
            BPreshuffle ? 0
                        : math::integer_least_multiple(b_block_desc_bk0_n_bk1.GetElementSpaceSize(),
                                                       max_lds_align);

        // LDS allocation for C shuffle in LDS
        constexpr auto c_block_size = [&]() {
            if constexpr(CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock::
                             Size() == 0)
            {
                return 0;
            }
            else if constexpr(
                CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock::Size() == 6)
            {
                constexpr auto
                    c_block_desc_mblock_mxdlperwave_mwavemperxdl_nblock_nxdlperwave_nwavenperxdl =
                        GetCBlockDescriptor_MBlock_NXdlPerWave_MWaveMPerXdl_NBlock_NXdlPerWave_NWaveNPerXdl(
                            DeviceArch{});
                return c_block_desc_mblock_mxdlperwave_mwavemperxdl_nblock_nxdlperwave_nwavenperxdl
                    .GetElementSpaceSize();
            }
            else
            {
                constexpr auto c_shuffle_block_desc_mblock_mperblock_nblock_nperblock =
                    GetCShuffleBlockDescriptor_MBlock_MPerBlock_NBlock_NPerBlock(DeviceArch{});
                return c_shuffle_block_desc_mblock_mperblock_nblock_nperblock.GetElementSpaceSize();
            }
        }();

        return math::max((a_block_space_size_aligned * sizeof(ADataType) / APackedSize +
                          b_block_space_size_aligned * sizeof(BDataType) / BPackedSize) *
                             NumLdsBuffer,
                         c_block_size * sizeof(CShuffleDataType));
    }

    template <bool TransposeC, typename BlockwiseGemmPipe>
    __device__ static constexpr auto GetCThreadDescriptor()
    {
        if constexpr(TransposeC)
        {
            // TODO: Support transposed MXGEMM
            static_assert(IsMxGemm == false);
            return BlockwiseGemmPipe::GetCThreadDescriptor_M0_N0_M1_N1_M2_N2_N3_N4();
        }
        else
        {
            if constexpr(IsMxGemm)
            {
                return BlockwiseGemmPipe::GetCThreadDescriptor_M0_N0_M1_N1_M2_N2_M3_M4_M5_N3();
            }
            else
            {
                return BlockwiseGemmPipe::GetCThreadDescriptor_M0_N0_M1_N1_M2_M3_M4_N2();
            }
        }
    }

    template <bool TransposeC, typename BlockwiseGemmPipe, typename CBlockDescriptor>
    __device__ static constexpr auto GetCBlockThreadDescriptor()
    {
        if constexpr(TransposeC)
        {
            static_assert(IsMxGemm == false);
            // c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp is only used to get lengths
            constexpr auto c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp =
                BlockwiseGemmPipe::GetCBlockDescriptor_M0_N0_M1_N1_M2_N2_N3_N4();

            constexpr auto M1 = c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp.GetLength(I2);
            constexpr auto N1 = c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp.GetLength(I3);
            constexpr auto M2 = c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp.GetLength(I4);
            constexpr auto N2 = c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp.GetLength(I5);
            constexpr auto N3 = c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp.GetLength(I6);
            constexpr auto N4 = c_block_desc_m0_n0_m1_n1_m2_n2_n3_n4_tmp.GetLength(I7);

            if constexpr(CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock::
                             Size() == 6)
            {
                return transform_tensor_descriptor(
                    CBlockDescriptor{},
                    make_tuple(make_freeze_transform(I0),
                               make_pass_through_transform(
                                   Number<CShuffleMXdlPerWavePerShuffle>{}), // M0 (MXdlPerWave) per
                                                                             // shuffle
                               make_unmerge_transform(make_tuple(M1,         // M1 = MWave
                                                                 M2)),       // M2 = MPerXdl
                               make_freeze_transform(I0),
                               make_pass_through_transform(
                                   Number<CShuffleNXdlPerWavePerShuffle>{}), // N0 (NXdlPerWave) per
                                                                             // shuffle
                               make_unmerge_transform(make_tuple(N1,         // N1 = NWave
                                                                 N2, // N2 * N3 * N4 = NPerXdl
                                                                 N3,
                                                                 N4))),
                    make_tuple(Sequence<0>{},
                               Sequence<1>{},
                               Sequence<2>{},
                               Sequence<3>{},
                               Sequence<4>{},
                               Sequence<5>{}),
                    make_tuple(Sequence<>{},
                               Sequence<0>{},
                               Sequence<2, 4>{},
                               Sequence<>{},
                               Sequence<1>{},
                               Sequence<3, 5, 6, 7>{}));
            }
            else
            {
                return transform_tensor_descriptor(
                    CBlockDescriptor{},
                    make_tuple(
                        make_freeze_transform(I0),
                        make_unmerge_transform(make_tuple(
                            Number<CShuffleMXdlPerWavePerShuffle>{}, // M0 (MXdlPerWave) per shuffle
                            M1,                                      // M1 = MWave
                            M2)),                                    // M2 = MPerXdl
                        make_freeze_transform(I0),
                        make_unmerge_transform(make_tuple(
                            Number<CShuffleNXdlPerWavePerShuffle>{}, // N0 (NXdlPerWave) per shuffle
                            N1,                                      // N1 = NWave
                            N2,                                      // N2 * N3 * N4 = NPerXdl
                            N3,
                            N4))),
                    make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}, Sequence<3>{}),
                    make_tuple(Sequence<>{},
                               Sequence<0, 2, 4>{},
                               Sequence<>{},
                               Sequence<1, 3, 5, 6, 7>{}));
            }
        }
        else
        {
            if constexpr(IsMxGemm)
            {
                constexpr auto MXdlPack = BlockwiseGemmPipe::MXdlPack;
                constexpr auto NXdlPack = BlockwiseGemmPipe::NXdlPack;
                static_assert(
                    CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock::Size() ==
                    4);
                constexpr auto c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp =
                    BlockwiseGemmPipe::GetCBlockDescriptor_M0_N0_M1_N1_M2_N2_M3_M4_M5_N3();

                constexpr auto M1 = c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp.GetLength(I2);
                constexpr auto N1 = c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp.GetLength(I3);
                constexpr auto M2 = c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp.GetLength(I4);
                constexpr auto N2 = c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp.GetLength(I5);
                constexpr auto M3 = c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp.GetLength(I6);
                constexpr auto M4 = c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp.GetLength(I7);
                constexpr auto M5 = c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp.GetLength(I8);
                constexpr auto N3 = c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp.GetLength(I9);
                return transform_tensor_descriptor(
                    CBlockDescriptor{},
                    make_tuple(
                        make_freeze_transform(I0),
                        make_unmerge_transform(make_tuple(
                            Number<CShuffleMXdlPerWavePerShuffle / MXdlPack>{}, // M0 (MXdlPerWave)
                                                                                // per shuffle
                            M1,                                                 // M1 = MWave
                            M2,                                                 // M2 = MXdlPack
                            M3, // M3 * M4 * M5 = MPerXdl
                            M4,
                            M5)),
                        make_freeze_transform(I0),
                        make_unmerge_transform(make_tuple(
                            Number<CShuffleNXdlPerWavePerShuffle / NXdlPack>{}, // N0 (NXdlPerWave)
                                                                                // per shuffle
                            N1,                                                 // N1 = NWave
                            N2,                                                 // N2 = NXdlPack
                            N3))),                                              // N3 = NPerXdl
                    make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}, Sequence<3>{}),
                    make_tuple(Sequence<>{},
                               Sequence<0, 2, 4, 6, 7, 8>{},
                               Sequence<>{},
                               Sequence<1, 3, 5, 9>{}));
            }
            else
            {
                // c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp is only used to get lengths
                constexpr auto c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp =
                    BlockwiseGemmPipe::GetCBlockDescriptor_M0_N0_M1_N1_M2_M3_M4_N2();

                constexpr auto M1 = c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp.GetLength(I2);
                constexpr auto N1 = c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp.GetLength(I3);
                constexpr auto M2 = c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp.GetLength(I4);
                constexpr auto M3 = c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp.GetLength(I5);
                constexpr auto M4 = c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp.GetLength(I6);
                constexpr auto N2 = c_block_desc_m0_n0_m1_n1_m2_m3_m4_n2_tmp.GetLength(I7);

                if constexpr(CShuffleBlockTransferClusterLengths_MBlock_MPerBlock_NBlock_NPerBlock::
                                 Size() == 6)
                {
                    return transform_tensor_descriptor(
                        CBlockDescriptor{},
                        make_tuple(make_freeze_transform(I0), // freeze mblock
                                   make_pass_through_transform(
                                       Number<CShuffleMXdlPerWavePerShuffle>{}), // M0 (MXdlPerWave)
                                                                                 // per shuffle
                                   make_unmerge_transform(make_tuple(
                                       M1, M2, M3, M4)),      // M1 = MWave, M2 * M3 * M4 = MPerXdl
                                   make_freeze_transform(I0), // freeze nblock
                                   make_pass_through_transform(
                                       Number<CShuffleNXdlPerWavePerShuffle>{}), // N0 (NXdlPerWave)
                                                                                 // per shuffle
                                   make_unmerge_transform(
                                       make_tuple(N1, N2))), // M1 = MWave, M2 * M3 * M4 = MPerXdl
                        make_tuple(Sequence<0>{},
                                   Sequence<1>{},
                                   Sequence<2>{},
                                   Sequence<3>{},
                                   Sequence<4>{},
                                   Sequence<5>{}),
                        make_tuple(Sequence<>{},
                                   Sequence<0>{},
                                   Sequence<2, 4, 5, 6>{},
                                   Sequence<>{},
                                   Sequence<1>{},
                                   Sequence<3, 7>{})

                    );
                }
                else
                {
                    return transform_tensor_descriptor(
                        CBlockDescriptor{},
                        make_tuple(make_freeze_transform(I0), // freeze mblock
                                   make_unmerge_transform(
                                       make_tuple(CShuffleMXdlPerWavePerShuffle,
                                                  M1,
                                                  M2,
                                                  M3,
                                                  M4)),       // M1 = MWave, M2 * M3 * M4 = MPerXdl
                                   make_freeze_transform(I0), // freeze nblock
                                   make_unmerge_transform(
                                       make_tuple(CShuffleNXdlPerWavePerShuffle,
                                                  N1,
                                                  N2))), // M1 = MWave, M2 * M3 * M4 = MPerXdl
                        make_tuple(Sequence<0>{}, Sequence<1>{}, Sequence<2>{}, Sequence<3>{}),
                        make_tuple(Sequence<>{},
                                   Sequence<0, 2, 4, 5, 6>{},
                                   Sequence<>{},
                                   Sequence<1, 3, 7>{}));
                }
            }
        }
    }

    template <bool TransposeC,
              typename BlockwiseGemmPipe,
              typename CThreadDescriptor,
              typename CBlockThreadDescriptor,
              typename CDEElementwiseOperation>
    __device__ static auto
    GetCThreadCopyVgprToLds(const BlockwiseGemmPipe& blockwise_gemm,
                            const CThreadDescriptor&,
                            const CBlockThreadDescriptor& c_block_thread_desc,
                            const CDEElementwiseOperation& cde_element_op)
    {
        const auto c_thread_mtx_on_block =
            blockwise_gemm.CalculateCThreadOriginDataIndex(I0, I0, I0, I0);

        const index_t m_thread_data_on_block = c_thread_mtx_on_block[I0];
        const index_t n_thread_data_on_block = c_thread_mtx_on_block[I1];

