        uint64_t q_ordinal = 0, chunk_ordinal = 0;
        for (uint32_t wave = 0; wave < header.num_waves; ++ wave) {
            const auto entry = entries[static_cast<uint64_t>(wave) * kNumSMs + entry_lane];
            if (entry.kv_split_begin == entry.kv_split_end)
                continue;
            if (entry.kv_split_begin > entry.kv_split_end or entry.kv_split_end > header.num_kv_splits or
                entry.num_q_tokens == 0 or entry.num_q_tokens > 2 or
                static_cast<uint64_t>(entry.q_token_base) + entry.num_q_tokens > num_q_tokens)
                continue;

            const auto count_chunks = [&](const KVSplitHeader& split_header) -> uint32_t {
                const uint32_t num_blocks = KVSplitHeader::get_num_kv_blocks(split_header.packed_num_kv_blocks);
                if (num_blocks > kBlocksPerSplit or split_header.q_token_base != entry.q_token_base)
                    return 0;
                return (num_blocks + kBlocksPerChunk - 1) / kBlocksPerChunk;
            };
            uint64_t entry_begin = 0, entry_end = 0, chunk_prefix = 0;
            if constexpr (kEntryBalance) {
                uint64_t total_chunks = 0;
                for (uint32_t split_idx = entry.kv_split_begin; split_idx < entry.kv_split_end; ++ split_idx)
                    total_chunks += count_chunks(splits[split_idx].header);
                entry_begin = total_chunks * partition / kWorkPartitions;
                entry_end = total_chunks * (partition + 1) / kWorkPartitions;
            }
            const uint32_t q_phase = q_ordinal & 1u;
            QOperands<kCacheQ and not kIsProducer> operands;
            if constexpr (kIsProducer) {
                pipeline_wait(pipeline.empty_q, q_phase ^ 1u);
                load_q<kIsFP4, SPARSE_BLOCK_KV, true, kNumProducerThreads>(smem, q, sf_q, weights, weights_stride, entry);
                pipeline_arrive(pipeline.full_q);
            } else {
                pipeline_wait(pipeline.full_q, q_phase);
                if constexpr (kCacheQ)
                    load_q_operands(operands, smem, tid - kNumProducerThreads);
            }
            for (uint32_t split_idx = entry.kv_split_begin; split_idx < entry.kv_split_end; ++ split_idx) {
                const auto split_header = splits[split_idx].header;
                const uint32_t num_blocks = KVSplitHeader::get_num_kv_blocks(split_header.packed_num_kv_blocks);
                const uint32_t chunk_count = count_chunks(split_header);
                uint32_t chunk_begin = chunk_count * partition / kWorkPartitions;
                uint32_t chunk_end = chunk_count * (partition + 1) / kWorkPartitions;
                if constexpr (kEntryBalance) {
                    chunk_begin = entry_begin <= chunk_prefix ? 0 :
                        static_cast<uint32_t>(min(static_cast<uint64_t>(chunk_count), entry_begin - chunk_prefix));
                    chunk_end = entry_end <= chunk_prefix ? 0 :
                        static_cast<uint32_t>(min(static_cast<uint64_t>(chunk_count), entry_end - chunk_prefix));
                    chunk_prefix += chunk_count;
                }
                for (uint32_t chunk = chunk_begin; chunk < chunk_end; ++ chunk, ++ chunk_ordinal) {
                    const uint32_t stage = chunk_ordinal & 1u;
                    const uint32_t phase = (chunk_ordinal / 2) & 1u;
                    if constexpr (kIsProducer) {
                        pipeline_wait(pipeline.empty_kv[stage], phase ^ 1u);
                        gather_async<kNumProducerThreads>(smem, stage, splits[split_idx].kv_block_infos,
                            chunk * kBlocksPerChunk, num_blocks, entry.num_q_tokens, accessor);
                        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                        pipeline_arrive(pipeline.full_kv[stage]);
                    } else {
                        pipeline_wait(pipeline.full_kv[stage], phase);
                        compute_chunk<kCacheQ>(smem, stage, tid - kNumProducerThreads, entry, split_header,
                            logits, logits_stride, output_cols, operands);
                        pipeline_arrive(pipeline.empty_kv[stage]);
                    }
                }
            }
            if constexpr (not kIsProducer)
                pipeline_arrive(pipeline.empty_q);
            ++ q_ordinal;
        }
    };
    if (is_producer)
        run_pipeline.template operator()<true>();
    else
        run_pipeline.template operator()<false>();
    __syncthreads();
}

