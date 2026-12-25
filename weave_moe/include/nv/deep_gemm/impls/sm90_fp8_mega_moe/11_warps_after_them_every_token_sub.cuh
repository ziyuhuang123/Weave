    // ---- WEAVE_REDUCE_WARPS dedicated streaming Reduce warps                  ----
    // Global participant ids: epilogue warps [0, kNumSMs * kNumEpilogueWarps), reduce
    // warps after them.  Every (token, sub-chunk) item of a ready chunk is reduced by
    // exactly one participant (static stride kTotalStreamWarps), zero SMEM.
    const auto stream_combine_mask = [&](const uint32_t& token_idx) -> uint32_t {
        const int stored_topk_slot_idx = lane_idx < kNumTopk ?
            static_cast<int>(__ldg(input_topk_idx_buffer.get_base_ptr<int64_t>() + token_idx * kNumTopk + lane_idx)) : -1;
        uint32_t total_mask = __ballot_sync(0xffffffff, stored_topk_slot_idx >= 0);
        if constexpr (kDedupScatActive) {
            bool keep_slot = false;
            if (stored_topk_slot_idx >= 0) {
                const uint32_t slot_dst_rank = static_cast<uint32_t>(stored_topk_slot_idx) / kNumExpertsPerRank;
                const uint32_t peer_mask = __match_any_sync(total_mask, slot_dst_rank);
                const uint32_t leader_lane = static_cast<uint32_t>(__ffs(peer_mask) - 1);
                keep_slot = kHbmScatQueueActive
                    ? (lane_idx == leader_lane)
                    : ((slot_dst_rank == sym_buffer.rank_idx) or (lane_idx == leader_lane));
            }
            total_mask = __ballot_sync(0xffffffff, keep_slot);
        }
        return total_mask;
    };
    // stream_stride is the live participant count: kTotalStreamWarps when the
    // Tier-3 gate keeps the dedicated Reduce lanes, kNumSMs*kNumEpilogueWarps
    // when it gates them off (the epilogue warps then cover every item).  The
    // chunk granularity kStreamChunks stays compile-time so all participants
    // agree on the item space regardless of the runtime stride.
    const auto stream_reduce_token_range = [&](const uint32_t my_warp_gid,
                                               const uint32_t tok_lo, const uint32_t tok_hi,
                                               const uint32_t stream_stride) {
        if constexpr (kCombineSyncChunkActive) {
            constexpr uint32_t kElemsPerVector = 8u;
            constexpr uint32_t kNumBF16PairsPerVector = kElemsPerVector / 2u;
            constexpr uint32_t kFineChunks = kHidden / 256u;
            constexpr uint32_t kDualChunks = ((kHidden % 512u) == 0u) ? (kHidden / 512u) : kFineChunks;
            constexpr uint32_t kStreamChunks =
                ((kCombineSyncChunk * kFineChunks) <= kTotalStreamWarps) ? kFineChunks : kDualChunks;
            constexpr uint32_t kStreamInputBytes = kCombineInputHiddenBytes / kStreamChunks;
            constexpr uint32_t kStreamOutputBytes = kCombineOutputHiddenBytes / kStreamChunks;
            constexpr uint32_t kStreamVecsPerLane = (kHidden / kStreamChunks) / (32u * kElemsPerVector);
            static_assert(kStreamVecsPerLane <= 2u, "Chunked stream combine expects <= 2 uint4 per lane");
            const bool y_aligned_16 = (reinterpret_cast<uintptr_t>(y) & 15u) == 0u;
                const uint32_t range_tokens = tok_hi - tok_lo;
                const uint32_t total_items = range_tokens * kStreamChunks;
                uint32_t cached_token = 0xffffffffu;
                uint32_t cached_mask = 0u;
                for (uint32_t work_id = my_warp_gid; work_id < total_items; work_id += stream_stride) {
                    const uint32_t token_idx = tok_lo + (work_id / kStreamChunks);
                    const uint32_t chunk = work_id % kStreamChunks;
                    if (token_idx != cached_token) {
                        cached_token = token_idx;
                        cached_mask = stream_combine_mask(token_idx);
                    }
                    const uint32_t input_off = chunk * kStreamInputBytes;
                    const uint32_t output_off = chunk * kStreamOutputBytes;
                    uint32_t mask = cached_mask;
                    float2 reduced[kStreamVecsPerLane * kNumBF16PairsPerVector] = {};
                    while (mask & (mask - 1u)) {
                        const uint32_t slot0 = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= (mask - 1u);
                        const uint32_t slot1 = static_cast<uint32_t>(__ffs(mask) - 1);
                        mask &= (mask - 1u);
                        const auto* src0 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot0).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        const auto* src1 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot1).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        uint4 v0[kStreamVecsPerLane], v1[kStreamVecsPerLane];
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j)
                            v0[j] = ptx::ld_evict_first(src0 + j * 32u + lane_idx);
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j)
                            v1[j] = ptx::ld_evict_first(src1 + j * 32u + lane_idx);
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                            const auto* bf0 = reinterpret_cast<const nv_bfloat162*>(&v0[j]);
                            const auto* bf1 = reinterpret_cast<const nv_bfloat162*>(&v1[j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++l) {
                                sm90_v0_accumulate(reduced[j * kNumBF16PairsPerVector + l], bf0[l]);
                                sm90_v0_accumulate(reduced[j * kNumBF16PairsPerVector + l], bf1[l]);
                            }
                        }
                    }
                    if (mask) {
                        const uint32_t slot0 = static_cast<uint32_t>(__ffs(mask) - 1);
                        const auto* src0 = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot0).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                            const uint4 v0 = ptx::ld_evict_first(src0 + j * 32u + lane_idx);
                            const auto* bf0 = reinterpret_cast<const nv_bfloat162*>(&v0);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++l)
                                sm90_v0_accumulate(reduced[j * kNumBF16PairsPerVector + l], bf0[l]);
                        }
                    }
                    auto* dst_y_ptr = math::advance_ptr<uint8_t>(
                        y, static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes + output_off);
                    if (y_aligned_16) {
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                            uint4 casted;
                            auto* casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++l)
                                casted_bf16[l] = __float22bfloat162_rn(reduced[j * kNumBF16PairsPerVector + l]);
                            *reinterpret_cast<uint4*>(dst_y_ptr + (j * 32u + lane_idx) * 16u) = casted;
                        }
                    } else {
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                            auto* dst_bf16 = reinterpret_cast<nv_bfloat16*>(dst_y_ptr + (j * 32u + lane_idx) * 16u);
                            #pragma unroll
                            for (uint32_t l = 0; l < kNumBF16PairsPerVector; ++l) {
                                const float2 r_pair = reduced[j * kNumBF16PairsPerVector + l];
                                dst_bf16[2u * l + 0u] = __float2bfloat16_rn(r_pair.x);
                                dst_bf16[2u * l + 1u] = __float2bfloat16_rn(r_pair.y);
                            }
                        }
                    }
                }
        }
    };

    // ---- Mid-kernel streaming Combine on the comm_owned SMEM engine ---------
    // One item = (token, BLOCK_N hidden-column block) -- exactly the slice the
    // comm warps scatter.  An item is ready once every valid top-k row has landed
    // that column block (arrival >= popc(mask)); the per-token claim bitmask then
    // hands it to exactly one participant, so the mid-kernel Reduce warps, the
    // epilogue warps and the whole-CTA tail pass all walk the same static
    // partition without double-writing y.
    // Ownership: every participant (epilogue warp, Reduce warp, tail warp) uses
    // gid = sm_idx * kAllCombWarpsPerSM + warp_in_cta with the same stride
    // kStreamParticipants, in the middle and in the tail.  Each item therefore
    // has exactly ONE visitor warp for the whole launch; the claim bit only
    // stops that warp from redoing its own item, so it is set with a no-return
    // red.or (the word's other bits belong to other warps) and read back in
    // program order -- no contended atomic, no claim race.
    constexpr uint32_t kStreamPairsPerVec = 4u;   // 8 bf16 lanes per uint4
    const auto stream_smem_reduce_rows = [&](const uint32_t token_idx, const uint32_t chunk,
                                             const uint32_t mask) {
        if constexpr (kSmemStreamCombineActive) {
            constexpr uint32_t kPairsPerVec = kStreamPairsPerVec;
            // Rows in flight per round: the same 4 x uint4 per lane of memory
            // parallelism as the R=0 all-idle register Combine (2 rows x 2 vecs).
#ifdef WEAVE_STREAM_ROWS_IN_FLIGHT
            // Internal A/B hook: rows of loads in flight per round (register
            // pressure of the whole-CTA tail on the 32-register frontend warps).
            constexpr uint32_t kRowsInFlight = static_cast<uint32_t>(WEAVE_STREAM_ROWS_IN_FLIGHT);
            DG_STATIC_ASSERT(kRowsInFlight >= 1u and kRowsInFlight <= 8u, "WEAVE_STREAM_ROWS_IN_FLIGHT must be 1..8");
#else
            constexpr uint32_t kRowsInFlight = kStreamVecsPerLane == 1u ? 4u : 2u;
#endif
            constexpr uint32_t kSubChunkInputBytes = kStreamItemCols * kCombineElementBytes;
            constexpr uint32_t kSubChunkOutputBytes = kStreamItemCols * sizeof(nv_bfloat16);
            const uint32_t input_off = chunk * kSubChunkInputBytes;
            const uint32_t output_off = chunk * kSubChunkOutputBytes;
            float2 reduced[kStreamVecsPerLane * kPairsPerVec] = {};
            uint32_t m = mask;
            #pragma unroll 1
            while (m) {
                uint4 v[kRowsInFlight][kStreamVecsPerLane];
                bool valid[kRowsInFlight];
                #pragma unroll
                for (uint32_t i = 0; i < kRowsInFlight; ++i) {
                    valid[i] = m != 0u;
                    if (valid[i]) {
                        const uint32_t slot = static_cast<uint32_t>(__ffs(m) - 1);
                        m &= (m - 1u);
                        const auto* src = reinterpret_cast<const uint4*>(
                            math::advance_ptr<uint8_t>(
                                combine_token_buffer.get_rank_buffer(slot).get_data_buffer(token_idx).get_base_ptr(),
                                input_off));
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j)
                            v[i][j] = ptx::ld_evict_first(src + j * 32u + lane_idx);
                    }
                }
                // Ascending slot order, one row at a time per element: the same
                // FP32 summation order as the single-row form.
                #pragma unroll
                for (uint32_t i = 0; i < kRowsInFlight; ++i) {
                    if (valid[i]) {
                        #pragma unroll
                        for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                            const auto* bf = reinterpret_cast<const nv_bfloat162*>(&v[i][j]);
                            #pragma unroll
                            for (uint32_t l = 0; l < kPairsPerVec; ++l)
                                sm90_v0_accumulate(reduced[j * kPairsPerVec + l], bf[l]);
                        }
                    }
                }
            }
            auto* dst_y = math::advance_ptr<uint8_t>(
                y, static_cast<uint64_t>(token_idx) * kCombineOutputHiddenBytes + output_off);
            if ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u) {
                #pragma unroll
                for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                    uint4 casted;
                    auto* casted_bf16 = reinterpret_cast<nv_bfloat162*>(&casted);
                    #pragma unroll
                    for (uint32_t l = 0; l < kPairsPerVec; ++l)
                        casted_bf16[l] = __float22bfloat162_rn(reduced[j * kPairsPerVec + l]);
                    *reinterpret_cast<uint4*>(dst_y + (j * 32u + lane_idx) * 16u) = casted;
                }
            } else {
                #pragma unroll
                for (uint32_t j = 0; j < kStreamVecsPerLane; ++j) {
                    auto* dst_bf16 = reinterpret_cast<nv_bfloat16*>(dst_y + (j * 32u + lane_idx) * 16u);
                    #pragma unroll
                    for (uint32_t l = 0; l < kPairsPerVec; ++l) {
                        const float2 r_pair = reduced[j * kPairsPerVec + l];
                        dst_bf16[2u * l + 0u] = __float2bfloat16_rn(r_pair.x);
                        dst_bf16[2u * l + 1u] = __float2bfloat16_rn(r_pair.y);
                    }
                }
            }
        }
    };

    // Work item -> (token, column block).  Default: token-major (v9).  With
    // COMBINE_SYNC_CHUNK = C > 0, tokens are grouped in C-token chunks and the
    // items of one chunk are column-major (all C tokens of column block 0, then
    // block 1, ...), so consecutive visitors poll the same L2 column block of a
    // token run, i.e. the order in which the scatter warps land them.  It is a
    // bijection on [0, num_tokens * kStreamSubChunks) (the last chunk may hold
    // fewer than C tokens), and the middle and the tail use the same map, so the
    // sole-visitor rule of the claim bits is unchanged.
    const auto stream_item_coords = [&](const uint32_t work_id, uint32_t& token_idx, uint32_t& chunk) {
        if constexpr (kStreamColMajor) {
            constexpr uint32_t kPer = kSmemCombChunk * kStreamSubChunks;
            const uint32_t c = work_id / kPer;
            const uint32_t r = work_id - c * kPer;
            const uint32_t tok_lo = c * kSmemCombChunk;
            const uint32_t ct = cute::min(kSmemCombChunk, num_tokens - tok_lo);
            chunk = r / ct;
            token_idx = tok_lo + (r - chunk * ct);
        } else {
            token_idx = work_id / kStreamSubChunks;
            chunk = work_id % kStreamSubChunks;
        }
    };

    // Middle-of-kernel step on one item: reduce it iff every valid top-k row
    // has landed its column block (arrival >= popc(mask)) and this visitor has
    // not reduced it yet.  Returns true iff it reduced the item.
    const auto stream_smem_try_item = [&](const uint32_t work_id) -> bool {
        if constexpr (kSmemStreamCombineActive and not kStreamMidOff) {
            uint32_t token_idx, chunk;
            stream_item_coords(work_id, token_idx, chunk);
            const uint32_t bit = 1u << chunk;
            // Repeated middle sweeps revisit the same items; an already
            // claimed one needs neither the top-k load nor the arrival poll.
            // Lane 0 issues the claim red.or below, so lane 0 reads it back
            // (program order) and broadcasts: the skip is warp-uniform.
            uint32_t claim_word = 0u;
            if (lane_idx == 0u)
                claim_word = ptx::ld_acq(stream_claim + token_idx);
            if (__shfl_sync(0xffffffffu, claim_word, 0) & bit)
                return false;
            const uint32_t mask = stream_combine_mask(token_idx);
            const uint32_t expected = static_cast<uint32_t>(__popc(mask)) * kStreamTilesPerItem;
            auto* arrival_ptr = stream_arrival + token_idx * kStreamRowBlocks + chunk;
            uint32_t ready = 0u;
            if (lane_idx == 0u)
                ready = (ptx::ld_acq_sys(arrival_ptr) >= expected) ? 1u : 0u;
            ready = __shfl_sync(0xffffffffu, ready, 0);
            if (not ready)
                return false;
            if (lane_idx == 0u)
                atomicOr(stream_claim + token_idx, bit);   // sole visitor: no-return red.or
            stream_smem_reduce_rows(token_idx, chunk, mask);
            return true;
        }
        return false;
    };

    // v11 gap-Reduce form of the step above: the comm warps (W0/W1) are not tied
    // to their own 2-of-20 sole-visitor share of the item space.  They walk the
    // global gap partition (all kNumSMs * kNumReduceWarps gap warps, any owner's
    // items) and claim with a returning atom.or, so two gap warps never reduce the
    // same item.  The item's static owner (epilogue mid sweep / whole-CTA tail)
    // skips it once the claim bit is visible; if the owner raced past the claim
    // word before the bit landed, both visitors write bit-identical BF16 (all
    // top-k rows had landed and the FP32 summation order is fixed), so a race
    // only costs a redundant reduce, never a wrong value.
    const auto stream_smem_try_item_any = [&](const uint32_t work_id) -> bool {
        if constexpr (kSmemStreamCombineActive and not kStreamMidOff) {
            uint32_t token_idx, chunk;
            stream_item_coords(work_id, token_idx, chunk);
            const uint32_t bit = 1u << chunk;
            uint32_t claim_word = 0u;
            if (lane_idx == 0u)
                claim_word = ptx::ld_acq(stream_claim + token_idx);
            if (__shfl_sync(0xffffffffu, claim_word, 0) & bit)
                return false;
            const uint32_t mask = stream_combine_mask(token_idx);
            const uint32_t expected = static_cast<uint32_t>(__popc(mask)) * kStreamTilesPerItem;
            auto* arrival_ptr = stream_arrival + token_idx * kStreamRowBlocks + chunk;
            uint32_t won = 0u;
            if (lane_idx == 0u and ptx::ld_acq_sys(arrival_ptr) >= expected)
                won = ((atomicOr(stream_claim + token_idx, bit) & bit) == 0u) ? 1u : 0u;
            if (__shfl_sync(0xffffffffu, won, 0) == 0u)
                return false;
            stream_smem_reduce_rows(token_idx, chunk, mask);
            return true;
        }
        return false;
    };
    constexpr uint32_t kGapReduceParticipants = kNumSMs * (kNumReduceWarps > 0u ? kNumReduceWarps : 1u);
    const uint32_t gap_reduce_gid = sm_idx * kNumReduceWarps +
        ((warp_idx >= kNumDispatchWarps - kNumReduceWarps) ? (warp_idx - (kNumDispatchWarps - kNumReduceWarps)) : 0u);

    // One full middle sweep over this visitor's items (epilogue warps, and the
    // Reduce warps' rank-skew loop).
    const auto stream_smem_reduce_items = [&](const uint32_t my_gid, const uint32_t stride) {
        if constexpr (kSmemStreamCombineActive) {
            const uint32_t total_items = num_tokens * kStreamSubChunks;
            for (uint32_t work_id = my_gid; work_id < total_items; work_id += stride)
                stream_smem_try_item(work_id);
        }
    };

