                    #pragma unroll
                    for (uint32_t umma_k_idx = kPostWorkerIdx; umma_k_idx < BLOCK_K / UMMA_K;
                         umma_k_idx += kNumPostWGs) {
                        const uint32_t hidden_pair_idx = umma_k_idx * (UMMA_K / 2) +
                                                         col_pair_idx * (UMMA_K / kNumLanesPerRowGroup / 2);
                        float2 x[kNumTokenRowsPerLane];
                        float2 residual[kNumTokenRowsPerLane][kNumRoutes];
                        #pragma unroll
                        for (uint32_t row_idx = 0; row_idx < kNumTokenRowsPerLane; ++ row_idx) {
                            x[row_idx] = __bfloat1622float2(
                                smem.x[io_stage_idx][get_bf16x2_offset(row_indices[row_idx], hidden_pair_idx)]);
                            #pragma unroll
                            for (uint32_t input_route_idx = 0; input_route_idx < kNumRoutes; ++ input_route_idx)
                                residual[row_idx][input_route_idx] = __bfloat1622float2(
                                    smem.residual[io_stage_idx][input_route_idx][get_bf16x2_offset(row_indices[row_idx], hidden_pair_idx)]);
                        }

                        // Wait MMA release of this worker's next A stage
                        CUTE_TIE_DECL(a_pipeline.advance(kNumPostWGs), a_stage_idx, a_phase);
                        smem.empty_a_barriers[a_stage_idx].wait(a_phase ^ 1u);
                        ptx::tcgen05_after_thread_sync();

                        float2 x1[kNumTokenRowsPerLane] = {};
                        float2 post_values[kNumRoutes][kNumTokenRowsPerLane];
                        #pragma unroll
                        for (uint32_t row_idx = 0; row_idx < kNumTokenRowsPerLane; ++ row_idx) {
                            #pragma unroll
                            for (uint32_t output_route_idx = 0; output_route_idx < kNumRoutes; ++ output_route_idx) {
                                const float2 post = row_post_coeff[output_route_idx];
                                const float post_coeff = row_idx == 0 ? post.x : post.y;
                                auto& post_value = post_values[output_route_idx][row_idx];
                                post_value = __fmul2_rn(x[row_idx], {post_coeff, post_coeff});
                                #pragma unroll
                                for (uint32_t input_route_idx = 0; input_route_idx < kNumRoutes; ++ input_route_idx) {
                                    const uint32_t comb_idx = input_route_idx * kNumRoutes + output_route_idx;
                                    const float2 comb = row_comb_coeff[comb_idx];
                                    const float coeff = row_idx == 0 ? comb.x : comb.y;
                                    post_value = __ffma2_rn(residual[row_idx][input_route_idx], {coeff, coeff}, post_value);
                                }
                                // NOTES: this BF16 round is the shared numerical boundary for all consumers.
                                const nv_bfloat162 post_value_bf16 = __float22bfloat162_rn(post_value);
                                post_value = __bfloat1622float2(post_value_bf16);
                                smem.residual[io_stage_idx][output_route_idx][
                                    get_bf16x2_offset(row_indices[row_idx], hidden_pair_idx)] = post_value_bf16;
                                hc_norm_sqr_sums[row_idx] = __ffma2_rn(post_value, post_value, hc_norm_sqr_sums[row_idx]);
                                if constexpr (kIsShifted) {
                                    const float2 pre = row_pre_coeff[output_route_idx];
                                    const float coeff = row_idx == 0 ? pre.x : pre.y;
                                    x1[row_idx] = __ffma2_rn(post_value, {coeff, coeff}, x1[row_idx]);
                                }
                            }
                        }

                        const auto tmem_values = reinterpret_cast<const uint32_t(*)[4]>(post_values);
                        const uint32_t tmem_addr = tmem_base + a_stage_idx * kNumTmemColumnsPerAStage;
                        cute::SM100_TMEM_STORE_16dp256b4x::copy(tmem_values[0][0], tmem_values[0][1], tmem_values[0][2], tmem_values[0][3],
                                                                tmem_values[1][0], tmem_values[1][1], tmem_values[1][2], tmem_values[1][3],
                                                                tmem_values[2][0], tmem_values[2][1], tmem_values[2][2], tmem_values[2][3],
                                                                tmem_values[3][0], tmem_values[3][1], tmem_values[3][2], tmem_values[3][3], tmem_addr);

                        if constexpr (kIsShifted) {
                            #pragma unroll
                            for (uint32_t row_idx = 0; row_idx < kNumTokenRowsPerLane; ++ row_idx) {
                                const nv_bfloat162 x1_bf16 = __float22bfloat162_rn(x1[row_idx]);
                                // NOTES: X1 is already rounded to BF16; accumulate without unpacking it back to FP32.
                                ptx::accumulate_square(x1_sqr_sums[row_idx], x1_bf16);
                                smem.x[io_stage_idx][get_bf16x2_offset(row_indices[row_idx], hidden_pair_idx)] = x1_bf16;
                            }
                        }

                        // All four warps have issued their route stores before A becomes visible to the MMA warp.
                        cutlass::arch::fence_view_async_tmem_store();
                        ptx::tcgen05_before_thread_sync();
                        smem.full_a_barriers[a_stage_idx].arrive();
                    }

                    // Make generic-proxy writes visible before the output-store warp reads through the TMA async proxy.
                    __syncwarp();
                    if (cute::elect_one_sync()) {
                        cute::tma_store_fence();
                        smem.store_ready_io_barriers[io_stage_idx].arrive();
                    }
                }

                // Wait only when register-held statistics are committed to shared rows reused by the next task.
                smem.empty_stats_barrier.wait(task_phase ^ 1u);

                // Four lanes own both column pairs of a row, independent of token batch size and SM scheduling.
                const float reduced_hc_norm_0 = math::warp_reduce_sum<kNumLanesPerRowGroup>(hc_norm_sqr_sums[0].x + hc_norm_sqr_sums[0].y);
                const float reduced_hc_norm_1 = math::warp_reduce_sum<kNumLanesPerRowGroup>(hc_norm_sqr_sums[1].x + hc_norm_sqr_sums[1].y);
                float reduced_x1_0, reduced_x1_1;
                if constexpr (kIsShifted) {
                    reduced_x1_0 = math::warp_reduce_sum<kNumLanesPerRowGroup>(x1_sqr_sums[0].x + x1_sqr_sums[0].y);
                    reduced_x1_1 = math::warp_reduce_sum<kNumLanesPerRowGroup>(x1_sqr_sums[1].x + x1_sqr_sums[1].y);
                }

                smem.hc_norm_sqr_sums[kPostWorkerIdx][row_indices[0]] = reduced_hc_norm_0;
                smem.hc_norm_sqr_sums[kPostWorkerIdx][row_indices[1]] = reduced_hc_norm_1;
                if constexpr (kIsShifted) {
                    smem.x1_sqr_sums[kPostWorkerIdx][row_indices[0]] = reduced_x1_0;
                    smem.x1_sqr_sums[kPostWorkerIdx][row_indices[1]] = reduced_x1_1;
                }
                __syncwarp();

                if (cute::elect_one_sync())
                    smem.full_stats_barrier.arrive();
                __syncwarp();
            }
        };
        warp_idx < (kFirstPostWGIdx + 1) * kNumWarpsPerWG ?
            run_post_worker(cute::Int<0>{}) : run_post_worker(cute::Int<1>{});
        cutlass::arch::warpgroup_reg_dealloc<kNumLightweightRegisters>();
    } else if (warp_idx < kMixWGIdx * kNumWarpsPerWG) {
        // WG3: workspace-epilogue worker, draining one split accumulator block per grid-stride task
        cutlass::arch::warpgroup_reg_dealloc<kNumLightweightRegisters>();

        const uint32_t warp_idx_in_wg = warp_idx % kNumWarpsPerWG;
        const uint32_t col_pair_idx = lane_idx & (kNumLanesPerRowGroup - 1);
        const uint32_t first_row_idx = get_first_row_idx();
        const uint32_t row_indices[kNumTokenRowsPerLane] = {first_row_idx, first_row_idx + kNumRowGroupsPerWarp};

        RingPipeline<kNumAccumStages> accum_pipeline;

        for (uint32_t task_idx = blockIdx.x, task_phase = 0; task_idx < num_tasks; task_idx += kNumSMs, task_phase ^= 1u) {
            const uint32_t m_block_idx = task_idx / kNumSplits;
            if (warp_idx_in_wg == 0)
                sched::mega_mhc::Mix::wait_init<kNumSplits>(gmem_split_barriers, m_block_idx);

            const uint32_t token_indices[kNumTokenRowsPerLane] = {m_block_idx * BLOCK_M + row_indices[0],
                                                                  m_block_idx * BLOCK_M + row_indices[1]};
            const auto gemm_partial = workspace.get_gemm_partial_ptr(task_idx);

            // Wait this split's accumulated HC outputs
            CUTE_TIE_DECL(accum_pipeline.advance(), accum_stage_idx, accum_phase);
            smem.full_accum_barriers[accum_stage_idx].wait(accum_phase);
            ptx::tcgen05_after_thread_sync();

            // Each group covers eight FP32 outputs per row; the 2x and 1x loads fetch all three groups.
            constexpr uint32_t kNumOutputValuesPerLoad = 32 / sizeof(float);
            constexpr uint32_t kNumOutputValuesPerLane = kNumOutputValuesPerLoad / kNumLanesPerRowGroup;
            DG_STATIC_ASSERT(kNumOutputValuesPerLoad % kNumLanesPerRowGroup == 0,
                             "Invalid workspace epilogue geometry");

            DG_STATIC_ASSERT(BLOCK_N == 3 * kNumOutputValuesPerLoad, "Unsupported workspace output width");
            uint32_t values[3 * kNumLanesPerRowGroup];
            const uint32_t tmem_addr = tmem_base + kAccumTmemStartColumn + accum_stage_idx * BLOCK_N;
            cute::SM100_TMEM_LOAD_16dp256b2x::copy(tmem_addr, values[0], values[1], values[2], values[3],
                                                              values[4], values[5], values[6], values[7]);
            cute::SM100_TMEM_LOAD_16dp256b1x::copy(tmem_addr + 2 * kNumOutputValuesPerLoad,
                                                   values[8], values[9], values[10], values[11]);
            cutlass::arch::fence_view_async_tmem_load();

            #pragma unroll
            for (uint32_t output_idx = 0; output_idx < BLOCK_N; output_idx += kNumOutputValuesPerLoad) {
                const uint32_t value_idx = output_idx / kNumOutputValuesPerLane;
                float2 row_values[kNumTokenRowsPerLane] = {
                    {__uint_as_float(values[value_idx]), __uint_as_float(values[value_idx + 1])},
                    {__uint_as_float(values[value_idx + 2]), __uint_as_float(values[value_idx + 3])}};
                #pragma unroll
                for (uint32_t row_idx = 0; row_idx < kNumTokenRowsPerLane; ++ row_idx) {
                    if (token_indices[row_idx] >= norm_args.num_tokens)
                        row_values[row_idx] = {0.0f, 0.0f};
                }

                *reinterpret_cast<float2*>(
                    gemm_partial + row_indices[0] * BLOCK_N + output_idx + col_pair_idx * kNumOutputValuesPerLane) = row_values[0];
                *reinterpret_cast<float2*>(
                    gemm_partial + row_indices[1] * BLOCK_N + output_idx + col_pair_idx * kNumOutputValuesPerLane) = row_values[1];
            }

            ptx::tcgen05_before_thread_sync();
            if (cute::elect_one_sync())
                smem.empty_accum_barriers[accum_stage_idx].arrive();

            // Gate this split's Mix arrival on all four epilogue warps and, in Normal, the output-store warp.
            smem.full_stats_barrier.wait(task_phase);

            if (lane_idx < kNumRowsPerWarp) {
                const uint32_t row_idx = warp_idx_in_wg * kNumRowsPerWarp + lane_idx;
                const auto hc_norm_sqr_sum_partial = workspace.get_hc_norm_sqr_sum_partial_ptr(task_idx);
                float row_hc_norm_sqr_sum = 0.0f;
                #pragma unroll
                for (uint32_t post_worker_idx = 0; post_worker_idx < kNumPostWGs; ++ post_worker_idx)
                    row_hc_norm_sqr_sum += smem.hc_norm_sqr_sums[post_worker_idx][row_idx];
                hc_norm_sqr_sum_partial[row_idx] = row_hc_norm_sqr_sum;
            }

            __syncwarp();
            if (cute::elect_one_sync()) {
                smem.empty_stats_barrier.arrive();
                smem.mix_arrival_barrier.arrive();
            }

            if (warp_idx_in_wg == 0) {
                smem.mix_arrival_barrier.wait(task_phase);
                if (cute::elect_one_sync())
                    sched::mega_mhc::Mix::arrive<kNumSplits>(gmem_split_barriers, m_block_idx);
            }
        }
    } else if (warp_idx < kNormWGIdx * kNumWarpsPerWG) {
        // WG4: four shifted Mix workers, one per warp
        if constexpr (kIsShifted) {
            cutlass::arch::warpgroup_reg_dealloc<kNumLightweightRegisters>();
            const uint32_t warp_idx_in_mix_wg = warp_idx - kMixWGIdx * kNumWarpsPerWG;
            for (uint32_t token_idx = blockIdx.x * kNumWarpsPerWG + warp_idx_in_mix_wg;
                 token_idx < norm_args.num_tokens; token_idx += kNumSMs * kNumWarpsPerWG)
                epilogue::mega_mhc::run_mix_task<kHidden, true>(
                    workspace, gmem_split_barriers, mix_args, token_idx, lane_idx);
        }
    }

    if constexpr (not kIsShifted) {
        // Normal repurposes WG4-5 immediately and each producer WG as soon as its static role retires.
        if (warp_idx >= kMixWGIdx * kNumWarpsPerWG)
            cutlass::arch::warpgroup_reg_dealloc<kNumLightweightRegisters>();

        const uint32_t wg_idx_in_cta = warp_idx / kNumWarpsPerWG;

        // Each Normal worker owns a distinct named barrier.
        cutlass::arch::NamedBarrier::sync(128, 1 + wg_idx_in_cta);
        cutlass::arch::warpgroup_reg_alloc<kNumNormalRegisters>();

        epilogue::mega_mhc::run_normal_worker<kHidden, kNumSMs, kStoreBF16, kStoreFP8, SF_BLOCK_M>(
            smem, workspace, wg_idx_in_cta, warp_idx % kNumWarpsPerWG, lane_idx,
            gmem_split_barriers, mix_args, norm_args);
        cutlass::arch::warpgroup_reg_dealloc<kNumControlRegisters>();
    } else {
        // WG5 starts immediately; retired Post workers join the same Norm task queue.
        const uint32_t wg_idx = warp_idx / kNumWarpsPerWG;
        if ((wg_idx >= kFirstPostWGIdx and wg_idx < kWorkspaceEpilogueWGIdx) or wg_idx == kNormWGIdx) {
            epilogue::mega_mhc::run_shifted_norm_worker<kHidden, kNumSMs, kNumShiftedNormRegisters,
                                                        kStoreBF16, kStoreFP8, SF_BLOCK_M>(
                smem, workspace, gmem_split_barriers, norm_args, lane_idx);
        }
    }

    // All roles must retire before the allocating warp releases TMEM.
    __syncthreads();
    if (warp_idx == 3)
        Allocator().free(tmem_base, kNumTmemCols);
