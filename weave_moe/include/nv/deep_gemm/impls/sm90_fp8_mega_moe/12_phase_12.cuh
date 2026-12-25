    // Ready-gated whole-CTA tail Combine (zero grid_sync, zero before-combine
    // NVLink barrier).  Every CTA warp (Dispatch, TMA-A/B, idle frontend, all
    // Math WGs) owns the static partition work_id = gid + k * kStreamParticipants
    // of the (token, item) space and reduces an item as soon as ALL of its
    // top-k rows have landed: the peers' scatter warps publish, per (warp, tile),
    // fence.acq_rel.sys + red.relaxed.sys.add on arrival[token, item] of the
    // token's home rank, and this warp acquires it with ld.acquire.sys
    // (arrival >= popc(topk mask) * kStreamTilesPerItem).  An SM that finishes
    // its last GEMM2 + Scatter tile early starts reducing ready items while the
    // straggler SMs / ranks are still scattering.
    //   Pass 1 visits the warp's items in order without blocking and records the
    //   not-yet-ready ones in a per-lane pending bitmask (item k -> lane k % 32,
    //   bit k / 32; items k >= 1024 are waited for in place); later passes
    //   revisit only pending items, sleeping briefly when a pass made no progress.
    //   Sole consumer (WEAVE_REDUCE_WARPS == 0): this warp is the only reader of
    //   arrival[item], and all `expected` red.adds of this launch have been
    //   acquired when it sees arrival >= expected, so it resets the word to 0
    //   right there: no end-of-kernel arrival clean (and no grid sync for it).
    //   The next launch's red.adds are ordered after this store by the
    //   end-of-kernel after-workspace-clean NVLink barrier (release on every rank).
    //   With WEAVE_REDUCE_WARPS > 0 the mid-kernel streaming Reduce may already
    //   have claimed an item (claim bit) and the end-of-kernel clean resets the
    //   arrival/claim words, so the tail only skips claimed items.
    const auto run_stream_smem_tail_combine = [&](const uint32_t warp_in_cta) {
        if constexpr (kSmemStreamCombineActive) {
            constexpr bool kSoleConsumer = (kNumReduceWarps == 0u);
            constexpr uint32_t kMaxPendingItems = 32u * 32u;
            const uint32_t total_items = num_tokens * kStreamSubChunks;
            const uint32_t gid = sm_idx * kAllCombWarpsPerSM + warp_in_cta;
            const auto t_start = clock64();
            // Returns true (warp-uniform) iff the item is done (reduced or claimed).
            const auto ready_item = [&](const uint32_t work_id, const bool blocking) -> bool {
                uint32_t token_idx, chunk;
                stream_item_coords(work_id, token_idx, chunk);
                if constexpr (not kSoleConsumer) {
                    // Lane 0 issued this visitor's red.or claims, so its own load
                    // sees them in program order; the shfl makes the skip uniform.
                    uint32_t claim_word = 0u;
                    if (lane_idx == 0u)
                        asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];"
                                     : "=r"(claim_word) : "l"(stream_claim + token_idx) : "memory");
                    claim_word = __shfl_sync(0xffffffffu, claim_word, 0);
                    if (claim_word & (1u << chunk))
                        return true;
                }
                const uint32_t mask = stream_combine_mask(token_idx);
                const uint32_t expected = static_cast<uint32_t>(__popc(mask)) * kStreamTilesPerItem;
                auto* arrival_ptr = stream_arrival + token_idx * kStreamRowBlocks + chunk;
                uint32_t ready = 1u;
                if (lane_idx == 0u and expected > 0u) {
                    uint32_t seen = ptx::ld_acq_sys(arrival_ptr);
                    while (blocking and seen < expected) {
                        __nanosleep(40);
                        if (clock64() - t_start >= comm::kNumTimeoutCycles)
                            asm volatile("trap;");
                        seen = ptx::ld_acq_sys(arrival_ptr);
                    }
                    ready = seen >= expected ? 1u : 0u;
                    if constexpr (kSoleConsumer) {
                        if (ready)
                            *arrival_ptr = 0u;
                    }
                }
                if (__shfl_sync(0xffffffffu, ready, 0) == 0u)
                    return false;
                stream_smem_reduce_rows(token_idx, chunk, mask);
                return true;
            };
            uint32_t pending = 0u;   // per lane: bit b <-> item k = 32 * b + lane
            uint32_t k = 0u;
            for (uint32_t work_id = gid; work_id < total_items; work_id += kStreamParticipants, ++ k) {
                const bool done = ready_item(work_id, k >= kMaxPendingItems);
                if (not done and lane_idx == (k & 31u))
                    pending |= 1u << (k >> 5);
            }
            while (__any_sync(0xffffffffu, pending != 0u)) {
                bool progress = false;
                #pragma unroll 1
                for (uint32_t b = 0u; b < 32u; ++ b) {
                    uint32_t lanes = __ballot_sync(0xffffffffu, (pending >> b) & 1u);
                    while (lanes != 0u) {
                        const uint32_t l = static_cast<uint32_t>(__ffs(lanes) - 1);
                        lanes &= lanes - 1u;
                        if (ready_item(gid + (32u * b + l) * kStreamParticipants, false)) {
                            progress = true;
                            if (lane_idx == l)
                                pending &= ~(1u << b);
                        }
                    }
                }
                if (not progress) {
                    __nanosleep(64);
                    if (lane_idx == 0u and clock64() - t_start >= comm::kNumTimeoutCycles)
                        asm volatile("trap;");
                }
            }
        }
    };

    // WEAVE_REDUCE_WARPS: the last kNumReduceWarps dispatch warps leave Pull and
    // stream-reduce ready combine chunks during Middle, cooperatively draining the
    // HBM scatter queue (scatter SMs only) so no chunk can starve its senders.
    const auto run_stream_reduce_warp = [&](const uint32_t disp_warp_idx) {
        if constexpr (kSmemStreamCombineActive) {
            // Middle pass on the SMEM engine: claim whatever is already ready and
            // skip the rest (the tail owns the leftovers).  The sweep keeps running
            // through the rank-skew window -- after this CTA's own scatter has
            // terminated (scat_meta.w == 1) while the peers are still landing
            // their top-k rows -- and only stops once the epilogue has entered the
            // tail (scat_meta.w == 2); the whole-CTA ready-gated tail then finishes
            // the rest, waiting per item on its arrival counter.
            // Stopping at the local terminate (the previous rule) left exactly the
            // skew window, where the data keeps arriving, without any Reduce
            // progress.  Dedicated Reduce warps are not part of the post-terminate
            // Dispatch<->Epilogue rendezvous (kScatHandoffSyncThreads); gap-Reduce
            // warps (kStreamGapReduce) enter this loop only AFTER it.  Either way,
            // waiting on the epilogue here cannot wedge it.  w is re-checked after
            // every item so the tail rendezvous is not held by a whole sweep.
            // The exit decision is warp-uniform: a 128-bit ld.shared.v4 has no
            // single-copy-atomicity guarantee against the epilogue's st.shared.v4,
            // so lanes could otherwise split on w and the full-mask ballot /
            // match / shfl inside the sweep would run with a partial warp.  The
            // loop must also only exit at w >= 2: these warps next arrive at the
            // post-tail Dispatch<->Epilogue rendezvous (barrier 1), which must not
            // overlap the still-pending post-terminate instance.
            // v11: gap-Reduce warps keep walking the global gap partition (any
            // owner, contended claim); dedicated Reduce warps their own share.
            const uint32_t my_gid = kStreamGapReduce ? gap_reduce_gid
                                                     : (sm_idx * kAllCombWarpsPerSM + disp_warp_idx);
            constexpr uint32_t kMyStride = kStreamGapReduce ? kGapReduceParticipants : kStreamParticipants;
            const uint32_t total_items = num_tokens * kStreamSubChunks;
            uint32_t work_id = my_gid;
            while (true) {
                const uint32_t meta_w = __shfl_sync(0xffffffffu, ptx::ld_shared(scat_meta_ptr).w, 0);
                if (meta_w >= 2u)
                    break;
                if (work_id >= total_items) {
                    work_id = my_gid;
                    __nanosleep(200);
                    continue;
                }
                if constexpr (kStreamGapReduce)
                    stream_smem_try_item_any(work_id);
                else
                    stream_smem_try_item(work_id);
                work_id += kMyStride;
            }
        } else if constexpr (kNumReduceWarps > 0u) {
            const uint32_t reduce_gid = kNumSMs * kNumEpilogueWarps + sm_idx * kNumReduceWarps +
                (disp_warp_idx - (kNumDispatchWarps - kNumReduceWarps));
            bool drain_done = not ScatterSmPol::is_active(sm_idx);
            const uint32_t num_chunks = math::ceil_div(num_tokens, kCombineSyncChunk);
            const auto drain_step = [&]() -> bool {
                if (drain_done) return false;
                const uint32_t q = hbm_queue_try_claim();
                if (q == kQueueDrained) { drain_done = true; return false; }
                if (q == kQueueNone) return false;
                hbm_queue_process_entry(q);
                return true;
            };
            for (uint32_t c_base = 0u; c_base < num_chunks; c_base += 64u) {
                const uint32_t n_batch = cute::min(64u, num_chunks - c_base);
                uint64_t pending = (n_batch == 64u) ? ~0ull : ((1ull << n_batch) - 1ull);
                while (pending != 0ull) {
                    bool progressed = drain_step();
                    uint64_t scan = pending;
                    while (scan != 0ull) {
                        const uint32_t bit = static_cast<uint32_t>(__ffsll(static_cast<long long>(scan)) - 1);
                        scan &= (scan - 1ull);
                        const uint32_t c = c_base + bit;
                        uint32_t is_ready = 0u;
                        if (lane_idx == 0u) {
                            uint32_t cur = 0u;
                            asm volatile("ld.acquire.sys.global.u32 %0, [%1];"
                                         : "=r"(cur)
                                         : "l"(workspace.get_combine_chunk_ready_ptr(c))
                                         : "memory");
                            const uint32_t tgt = *workspace.get_combine_chunk_target_ptr(c);
                            is_ready = (cur >= tgt) ? 1u : 0u;
                        }
                        is_ready = __shfl_sync(0xffffffffu, is_ready, 0);
                        if (is_ready) {
                            pending &= ~(1ull << bit);
                            progressed = true;
                            const uint32_t tok_lo = c * kCombineSyncChunk;
                            const uint32_t tok_hi = cute::min(tok_lo + kCombineSyncChunk, num_tokens);
                            stream_reduce_token_range(reduce_gid, tok_lo, tok_hi, kTotalStreamWarps);
                        }
                    }
                    if (not progressed) {
                        __nanosleep(200);
                    }
                }
            }
            while (not drain_done) {
                if (not drain_step())
                    __nanosleep(200);
            }
        }
    };

    const auto run_hbm_scatter_queue_drain = [&]() {
        if constexpr (kHbmScatQueueActive) {
            const bool is_scatter_sm = ScatterSmPol::is_active(sm_idx);
            if (not is_scatter_sm or warp_idx >= kNumScatWarps) {
                // Quiet dispatch warps: Pull is complete; do not touch L2/NVLink.
                if constexpr (not kCombineSyncChunkActive) {
                    while (ptx::ld_acq(hbm_epilogue_done) < kNumSMs) {
                        __nanosleep(2000);
                    }
                }
                return;
            }

            while (true) {
                uint32_t queue_idx = 0xffffffffu;
                if (lane_idx == 0u) {
                    while (true) {
                        const uint32_t head = ptx::ld_acq(hbm_queue_head);
                        uint32_t tail = ptx::ld_acq(hbm_queue_tail);
                        if (head >= tail) {
                            if (ptx::ld_acq(hbm_epilogue_done) >= kNumSMs) {
                                // Acquire the producer epoch before re-reading the
                                // tail; otherwise a stale tail read could make the
                                // drainer exit with rows still queued.
                                tail = ptx::ld_acq(hbm_queue_tail);
                                if (head >= tail) {
                                    break;
                                }
                            } else {
                                __nanosleep(200);
                                continue;
                            }
                        }
                        if (atomicCAS(hbm_queue_head, head, head + 1u) == head) {
                            queue_idx = head;
                            break;
                        }
                    }
                    if (queue_idx != 0xffffffffu) {
                        while (ptx::ld_acq(hbm_queue_ready + queue_idx) == 0u) {
                            __nanosleep(50);
                        }
                    }
                }
                queue_idx = __shfl_sync(0xffffffffu, queue_idx, 0);
                if (queue_idx == 0xffffffffu) {
                    break;
                }

                hbm_queue_process_entry(queue_idx);
            }
            // Order every peer-memory store before CTA/NVLink barriers that release combine.
            if constexpr (not kCombineSyncChunkActive) {
                ptx::fence_acq_rel_sys();
            }
        }
    };

    const auto run_all_idle_reg_combine = [&](const uint32_t& comb_warp_global_id,
                                              const uint32_t& comb_warp_global_stride) {
        if constexpr (kWeaveSm90AllIdleCombActive) {
            auto run_chunked = [&]<uint32_t kRunChunks>() {
                constexpr uint32_t kElemsPerVector = 8u;
                constexpr uint32_t kNumBF16PairsPerVector = 4u;
                constexpr uint32_t kRunChunkElems = kHidden / kRunChunks;
                constexpr uint32_t kRunInputBytes = kCombineInputHiddenBytes / kRunChunks;
                constexpr uint32_t kRunOutputBytes = kCombineOutputHiddenBytes / kRunChunks;
                constexpr uint32_t kRunVecsPerLane = kRunChunkElems / (32u * kElemsPerVector);
                static_assert(kRunVecsPerLane <= 2u, "All-idle register combine expects <= 2 uint4 per lane");
                const uint32_t total_items = num_tokens * kRunChunks;
                const bool y_aligned_16 = (reinterpret_cast<uintptr_t>(y) & 15u) == 0u;
                uint32_t cached_token = 0xffffffffu;
                uint32_t cached_mask = 0u;
                for (uint32_t work_id = comb_warp_global_id;
                     work_id < total_items;
                     work_id += comb_warp_global_stride) {
                    const uint32_t token_idx = work_id / kRunChunks;
                    const uint32_t chunk = work_id - token_idx * kRunChunks;
                    if (token_idx != cached_token) {
                        cached_token = token_idx;
                        const int stored_slot = lane_idx < kNumTopk
                            ? static_cast<int>(__ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() +
                                                     token_idx * kNumTopk + lane_idx))
                            : -1;
                        cached_mask = __ballot_sync(0xffffffff, stored_slot >= 0);
                    }
                    const uint32_t input_off = chunk * kRunInputBytes;
                    const uint32_t output_off = chunk * kRunOutputBytes;
                    uint32_t mask = cached_mask;
                    float2 reduced[kRunVecsPerLane * kNumBF16PairsPerVector] = {};
                    while (mask & (mask - 1u)) {
                        const uint32_t s0 = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= (mask - 1u);
                        const uint32_t s1 = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= (mask - 1u);
                        const auto* src0 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(s0).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        const auto* src1 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(s1).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        uint4 v0[kRunVecsPerLane], v1[kRunVecsPerLane];
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) v0[j] = ptx::ld_evict_first(src0 + j * 32u + lane_idx);
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) v1[j] = ptx::ld_evict_first(src1 + j * 32u + lane_idx);
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            const auto* bf0 = reinterpret_cast<const nv_bfloat162*>(&v0[j]);
                            const auto* bf1 = reinterpret_cast<const nv_bfloat162*>(&v1[j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l) {
                                sm90_v0_accumulate(reduced[j * kNumBF16PairsPerVector + l], bf0[l]);
                                sm90_v0_accumulate(reduced[j * kNumBF16PairsPerVector + l], bf1[l]);
                            }
                        }
                    }
                    if (mask) {
                        const uint32_t s0 = static_cast<uint32_t>(__ffs(mask) - 1);
                        const auto* src0 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(s0).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            const uint4 v0 = ptx::ld_evict_first(src0 + j * 32u + lane_idx);
                            const auto* bf0 = reinterpret_cast<const nv_bfloat162*>(&v0);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                sm90_v0_accumulate(reduced[j * kNumBF16PairsPerVector + l], bf0[l]);
                        }
                    }
                    auto* dst_y_ptr = math::advance_ptr<uint8_t>(
                        y, static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes + output_off);
                    if (y_aligned_16) {
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            uint4 casted;
                            auto* casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l)
                                casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumBF16PairsPerVector + l]);
                            *reinterpret_cast<uint4*>(dst_y_ptr + (j * 32u + lane_idx) * 16u) = casted;
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0; j < kRunVecsPerLane; ++ j) {
                            auto* dst_bf16 = reinterpret_cast<nv_bfloat16*>(dst_y_ptr + (j * 32u + lane_idx) * 16u);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++ l) {
                                const float2 r_pair = reduced[j * kNumBF16PairsPerVector + l];
                                dst_bf16[2u * l + 0u] = __float2bfloat16_rn(r_pair.x);
                                dst_bf16[2u * l + 1u] = __float2bfloat16_rn(r_pair.y);
                            }
                        }
                    }
                }
            };
            constexpr uint32_t kFineChunks = kHidden / 256u;
            constexpr uint32_t kDualChunks = kHidden / 512u;
            if (num_tokens * kFineChunks <= comb_warp_global_stride) {
                run_chunked.template operator()<kFineChunks>();
            } else {
                run_chunked.template operator()<kDualChunks>();
            }
        }
    };

    // ROLE 1: DISPATCH WARPS
    if constexpr (kRoleMode <= 1) {
    if (warp_idx < kNumDispatchWarps) {
        cutlass::arch::warpgroup_reg_dealloc<kNumDispatchRegisters>();
        SM90_MOE_PROF_DISP_OPEN(MegaMoEPhase, sm_idx, warp_idx, lane_idx, kNumDispatchWarps);

