
__device__ __forceinline__ bool weave_xcd_claim_work(
    WeaveXcdPlan* xp, uint32_t* curs, unsigned my_xcd, unsigned n_blocks,
    unsigned chunk_mt, unsigned& out_mt, unsigned& out_nb) {
    (void)chunk_mt;
    const unsigned ndom = xp->num_domains;
    if (ndom == 1u) {
        const unsigned q_total = xp->xcd_mt_begin[1] * n_blocks;
        if (__hip_atomic_load(curs, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >= q_total)
            return false;
        const unsigned w = __hip_atomic_fetch_add(
            curs, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (w >= q_total) return false;
        out_mt = w / n_blocks;
        out_nb = w - out_mt * n_blocks;
        return true;
    }
    for (unsigned step = 0u; step < 4u; ++step) {
        const unsigned q = (my_xcd + step) & 3u;
        const unsigned mt_base = xp->xcd_mt_begin[q];
        const unsigned mt_end  = xp->xcd_mt_begin[q + 1u];
        if (mt_base >= mt_end) continue;
        const unsigned q_total = (mt_end - mt_base) * n_blocks;
        if (__hip_atomic_load(curs + q, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT) >= q_total)
            continue;
        const unsigned w = __hip_atomic_fetch_add(
            curs + q, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        if (w >= q_total) continue;
        const unsigned mt_rel = w / n_blocks;
        out_mt = xp->mt_order[mt_base + mt_rel];
        out_nb = w - mt_rel * n_blocks;
        return true;
    }
    return false;
}

#ifndef WEAVE_STAGE1_GATHER_IDS
#define WEAVE_STAGE1_GATHER_IDS(env) (reinterpret_cast<int*>((env).base.sorted_ids))
#endif

#ifndef WEAVE_4WAVE_BARRIER_DEFINED
#define WEAVE_4WAVE_BARRIER_DEFINED
__device__ __forceinline__ void weave_4wave_barrier_65440() {
    __builtin_amdgcn_s_waitcnt(0xc07f);
    __builtin_amdgcn_wave_barrier();
    __threadfence_block();
    const unsigned tid = threadIdx.x;
    if (tid < 256u && (tid & 63u) == 0u) {
        const unsigned w = tid >> 6u;
        volatile unsigned* sbar = reinterpret_cast<volatile unsigned*>(
            g_v1262_phase_arena + 65440u);
        const unsigned next = sbar[w] + 1u;
        sbar[w] = next;
        __builtin_amdgcn_s_waitcnt(0xc07f);
        while (sbar[0] < next || sbar[1] < next || sbar[2] < next || sbar[3] < next) {
            asm volatile("s_nop 0\n" ::: "memory");
        }
    }
    __builtin_amdgcn_s_waitcnt(0xc07f);
    __builtin_amdgcn_wave_barrier();
    __threadfence_block();
}
#endif

__device__ __forceinline__ unsigned long long weave_clock() {
    return (unsigned long long)__builtin_amdgcn_s_memrealtime();
}

__device__ __forceinline__ void weave_error(unsigned* error, unsigned code) {
    if (error) (void)atomicCAS(error, 0u, code);
}

__device__ __forceinline__ float weave_weight_value(uint16_t bits, bool fp16) {
    if (fp16) return __half2float(__ushort_as_half(bits));
    return __uint_as_float((unsigned)bits << 16);
}

template <typename DispatchEnv>
__device__ __forceinline__ const uint8_t* weave_recv_payload_base(const DispatchEnv& env) {
    const auto& e = env.base;
    return reinterpret_cast<const uint8_t*>(
        reinterpret_cast<const uint64_t*>(e.peer_payload_table)[e.rank]) -
        static_cast<uint64_t>(e.rank) * e.capacity * e.payload_bytes;
}
template <typename DispatchEnv>
__device__ __forceinline__ const float* weave_recv_scale_base(const DispatchEnv& env) {
    const auto& e = env.base;
    return reinterpret_cast<const float*>(
        reinterpret_cast<const uint64_t*>(e.peer_scale_table)[e.rank]) -
        static_cast<uint64_t>(e.rank) * e.capacity * e.scale_groups;
}

__device__ __forceinline__ bool weave_wait_tile_payload_ready(
    const unsigned* recv_ready,
    const int* stage1_gather_ids,
    const WeaveMTileDesc& tile,
    unsigned pad_gather_slot,
    unsigned long long* trace_slot,
    unsigned* error_slot) {
    const unsigned tid = threadIdx.x & 255u;
    const unsigned grp_sh = (threadIdx.x >= 256u) ? 32u : 0u;
    volatile WeaveBk64LocalU32* fail_sh = reinterpret_cast<volatile WeaveBk64LocalU32*>(
        reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65492u + grp_sh));
    if (tid == 0u) *fail_sh = 0u;
    weave_4wave_barrier_65440();
    if (tid < tile.valid_rows) {
        const unsigned row = tile.row_start + tid;
        const unsigned phys_slot = static_cast<unsigned>(stage1_gather_ids[row]);
        if (phys_slot != pad_gather_slot) {
            const unsigned long long t_start = weave_clock();
            unsigned spins = 0u;
            while (__hip_atomic_load(recv_ready + phys_slot, __ATOMIC_RELAXED,
                                     __HIP_MEMORY_SCOPE_SYSTEM) < 1u) {
                if ((spins & 63u) == 0u && (weave_clock() - t_start >= WEAVE_EP8_READY_TIMEOUT_TICKS)) {
                    if (trace_slot) *trace_slot = 203ull;
                    weave_error(error_slot, 203u);
                    *fail_sh = 1u;
                    break;
                }
                if (spins < 256u) {
                    asm volatile("s_nop 0\n" ::: "memory");
                } else {
                    __builtin_amdgcn_s_sleep(1);
                }
                ++spins;
            }
        }
    }
    __syncwarp();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
    weave_4wave_barrier_65440();
    return *fail_sh == 0u;
}

__device__ __forceinline__ unsigned weave_rp_wait_val_4wave(
    const unsigned* flag_ptr, unsigned* error, unsigned err_code) {
    const unsigned tid = threadIdx.x;
    volatile WeaveBk64LocalU32* sh = reinterpret_cast<volatile WeaveBk64LocalU32*>(
        reinterpret_cast<uintptr_t>(g_v1262_phase_arena + 65472u));
    weave_4wave_barrier_65440();
    if (tid == 0u) {
        const unsigned long long t0 = weave_clock();
        unsigned spins = 0u;
        unsigned val = __hip_atomic_load(flag_ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        while (val == 0u) {
            if ((spins & 63u) == 63u && (weave_clock() - t0 >= WEAVE_EP8_READY_TIMEOUT_TICKS)) {
                weave_error(error, err_code);
                val = 2u;
                break;
            }
            if (spins < 512u) {
                asm volatile("s_nop 0\n" ::: "memory");
            } else {
                __builtin_amdgcn_s_sleep(1);
            }
            ++spins;
            val = __hip_atomic_load(flag_ptr, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "agent");
        *sh = val;
    }
    weave_4wave_barrier_65440();
    const unsigned out = *sh;
    weave_4wave_barrier_65440();
    return out;
}

// ============================================================================
// 80-CTA (20,480 threads across all 80 CUs!) Parallel Route Plan & Scatter
// Drops S=16384 route_plan from 891 us -> < 60 us (15x speedup)!
// ============================================================================
template <typename DispatchEnv, typename Ov1Ext>
__device__ __forceinline__ bool v983_route_plan_parallel_80cta(
    const DispatchEnv& env, const Ov1Ext& o, void* arena) {
    const auto& e = env.base;
    const auto& ck = env.ck;
    const unsigned cta = blockIdx.x;
    const unsigned tid = threadIdx.x;
    if (tid >= 256u) return true;

    const unsigned local_experts = (e.world > 0u) ? (e.n_experts / e.world) : 0u;
    const bool fp16 = (e.flags & 2u) != 0u;
    const unsigned region_bytes = V809_META_HEADER + e.capacity * V809_META_STRIDE;

    auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
    auto* trace = reinterpret_cast<unsigned long long*>(o.trace);
    auto* counts = reinterpret_cast<unsigned*>(e.expert_counts);
    auto* offsets = reinterpret_cast<unsigned*>(ck.ck_m64_offsets);
    auto* stage1_ids = WEAVE_STAGE1_GATHER_IDS(env);
    auto* stage2_ids = reinterpret_cast<int*>(ck.ck_m64_sorted_ids);
    auto* route_id = reinterpret_cast<unsigned*>(o.row_route_id);
    auto* route_weight = reinterpret_cast<float*>(o.stage2_weights);
    auto* bucket_rows = reinterpret_cast<unsigned*>(o.bucket_route_rows);
    auto* source_rows = reinterpret_cast<unsigned*>(e.source_bucket_rows);

    auto* plan = reinterpret_cast<WeaveTilePlanTable*>(ck.ck_a);
    auto* descs = reinterpret_cast<WeaveMTileDesc*>(reinterpret_cast<char*>(ck.ck_a) + 64);
    auto* g_hist = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(ck.ck_a) + 49152); // [1024]
    auto* g_curs = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(ck.ck_a) + 53248); // [1024]
    auto* g_stat = reinterpret_cast<unsigned*>(reinterpret_cast<char*>(ck.ck_a) + 57344); // [16]

    WeaveLdsU8* lds = reinterpret_cast<WeaveLdsU8*>(reinterpret_cast<uintptr_t>(g_v1262_phase_arena));
    (void)arena;
    WeaveLdsU32* lds_hist = reinterpret_cast<WeaveLdsU32*>(lds); // 0..4095
    WeaveLdsU32* fail_lds = reinterpret_cast<WeaveLdsU32*>(lds + 65484u);

    // ------------------------------------------------------------------------
    // Step 1: CTA 0 validates meta_ready, loads source_rows, zeroes g_hist/g_stat
    // ------------------------------------------------------------------------
    if (cta == 0u) {
        if (e.world == 0u || e.world > 16u || local_experts == 0u || local_experts > 64u) {
            if (tid == 0u) {
                weave_error(reinterpret_cast<unsigned*>(e.error), 123u);
                __hip_atomic_store(pf + 5u, 2u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
                // Fail-fast: release comm waves 4..7 (they wait on pf[1]) so the
                // kernel exits promptly instead of spinning the full wait budget.
                __hip_atomic_store(pf + 1u, 2u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
            }
            return false;
        }
        if (tid == 0u) *fail_lds = 0u;
        weave_4wave_barrier_65440();

        const auto* recv_progress = reinterpret_cast<const V809SourceProgress*>(
            reinterpret_cast<const unsigned char*>(
                reinterpret_cast<const uint64_t*>(e.peer_progress_table)[e.rank]) -
            static_cast<uint64_t>(e.rank) * sizeof(V809SourceProgress));
        if (tid < e.world) {
            const unsigned src = tid;
            const unsigned long long started = weave_clock();
            const unsigned* meta_p = reinterpret_cast<const unsigned*>(&recv_progress[src].meta_ready);
            unsigned spins = 0u;
            while (__hip_atomic_load(meta_p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM) != V809_PROGRESS_MAGIC) {
                if ((spins & 63u) == 0u && (weave_clock() - started >= WEAVE_EP8_READY_TIMEOUT_TICKS)) {
                    if (tid == 0u) v983_store_system(reinterpret_cast<unsigned*>(trace + 31u), 8u);
                    weave_error(reinterpret_cast<unsigned*>(e.error), 120u);
                    *fail_lds = 1u;
                    break;
                }
                if (spins < 256u) {
                    asm volatile("s_nop 0\n" ::: "memory");
                } else {
                    __builtin_amdgcn_s_sleep(1);
                }
                ++spins;
            }
        }
        __syncwarp();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "");
        weave_4wave_barrier_65440();

        if (*fail_lds == 0u && tid < e.world) {
            const unsigned src = tid;
            const unsigned char* region = reinterpret_cast<const unsigned char*>(e.recv_meta) +
                                          static_cast<uint64_t>(src) * region_bytes;
            const unsigned n = static_cast<unsigned>(*reinterpret_cast<const uint64_t*>(region));
            if (n > e.capacity) {
                source_rows[src] = 0u;
                weave_error(reinterpret_cast<unsigned*>(e.error), 121u);
                *fail_lds = 1u;
            } else {
                source_rows[src] = n;
            }
        }
        for (unsigned i = tid; i < e.world * local_experts; i += 256u) g_hist[i] = 0u;
        if (tid < 8u) g_stat[tid] = 0u;
        weave_4wave_barrier_65440();

        if (tid == 0u) {
            // The agent-scope release store below publishes source_rows/g_hist/g_stat.
            const unsigned s1 = (*fail_lds != 0u) ? 2u : 1u;
            __hip_atomic_store(pf + 5u, s1, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
            // Fail-fast: on Step-1 failure also publish pf[1]=2 so comm waves 4..7
            // (and the final combine gate) exit immediately instead of spinning the
            // full v983_wait_ge budget (~400 ms) waiting for a plan that never comes.
            if (s1 == 2u) __hip_atomic_store(pf + 1u, 2u, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
        }
    }

    // ------------------------------------------------------------------------
    // Step 2: All 80 CTAs (20,480 threads) scan recv_meta -> CTA LDS hist -> g_hist
    // ------------------------------------------------------------------------
    if (weave_rp_wait_val_4wave(pf + 5u, reinterpret_cast<unsigned*>(e.error), 211u) != 1u)
        return false;

    const unsigned n_bins = e.world * local_experts;
    for (unsigned i = tid; i < n_bins; i += 256u) lds_hist[i] = 0u;
    if (tid == 0u) *fail_lds = 0u;
    weave_4wave_barrier_65440();

    const unsigned gtid = cta * 256u + tid;
    constexpr unsigned kGridThreads = 80u * 256u;

    for (unsigned src = 0u; src < e.world; ++src) {
        const unsigned n = source_rows[src];
        const unsigned char* region = reinterpret_cast<const unsigned char*>(e.recv_meta) +
                                      static_cast<uint64_t>(src) * region_bytes;
        for (unsigned slot = gtid; slot < n; slot += kGridThreads) {
            const auto* m = reinterpret_cast<const V809Meta*>(
                region + V809_META_HEADER + static_cast<uint64_t>(slot) * V809_META_STRIDE);
            if (m->nexp > e.topk || m->nexp > V809_MAX_TOPK) {
                weave_error(reinterpret_cast<unsigned*>(e.error), 122u);
                *fail_lds = 1u;
                continue;
            }
            for (unsigned k = 0u; k < m->nexp; ++k) {
                const unsigned lid = m->lid[k];
                if (lid >= local_experts) {
                    weave_error(reinterpret_cast<unsigned*>(e.error), 123u);
                    *fail_lds = 1u;
                } else {
                    __hip_atomic_fetch_add(lds_hist + (src * local_experts + lid), 1u,
                                           __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_WORKGROUP);
                }
            }
        }
    }
    weave_4wave_barrier_65440();

    if (*fail_lds != 0u && tid == 0u) {
        __hip_atomic_fetch_or(g_stat + 3u, 1u, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
    }
    for (unsigned i = tid; i < n_bins; i += 256u) {
        const unsigned v = lds_hist[i];
        if (v != 0u) {
            __hip_atomic_fetch_add(g_hist + i, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
        }
    }
    weave_4wave_barrier_65440();

    volatile WeaveBk64LocalU32* sh_last = reinterpret_cast<volatile WeaveBk64LocalU32*>(
        lds + 65476u);
    if (tid == 0u) {
        // acq_rel RMW below publishes this CTA's g_hist adds.
        *sh_last = (__hip_atomic_fetch_add(g_stat + 0u, 1u, __ATOMIC_ACQ_REL,
                                           __HIP_MEMORY_SCOPE_AGENT) + 1u == 80u) ? 1u : 0u;
    }
    weave_4wave_barrier_65440();

    // ------------------------------------------------------------------------
    // Step 3: Last CTA builds WeaveTilePlanTable, WeaveMTileDesc[], g_curs[], padding
    // ------------------------------------------------------------------------
    if (*sh_last != 0u) {
        WeaveLdsU32* plan_counts = reinterpret_cast<WeaveLdsU32*>(lds + 16384u); // [64]
        WeaveLdsU32* plan_padded = reinterpret_cast<WeaveLdsU32*>(lds + 16640u); // [64]
        WeaveLdsU32* plan_tiles  = reinterpret_cast<WeaveLdsU32*>(lds + 16896u); // [64][5]
        if (tid == 0u) *fail_lds = g_stat[3];
        weave_4wave_barrier_65440();

        if (*fail_lds == 0u) {
            WeaveLdsU32* exp_tiles     = reinterpret_cast<WeaveLdsU32*>(lds + 18176u); // [64]
            WeaveLdsU32* exp_dom       = reinterpret_cast<WeaveLdsU32*>(lds + 18432u); // [64]
            WeaveLdsU32* exp_write_cur = reinterpret_cast<WeaveLdsU32*>(lds + 18688u); // [64]
            WeaveLdsU32* use_cap64_lds = reinterpret_cast<WeaveLdsU32*>(lds + 18944u); // [1]
            // Wave 0 covers all local_experts <= 64 in one pass; 6-step warp shuffle gives
            // total_padded_rows with ZERO extra barriers and ZERO serial loops!
            if (tid < 64u) {
                uint32_t c = 0u, q = 0u, pad = 0u;
                if (tid < local_experts) {
                    for (unsigned src = 0u; src < e.world; ++src)
                        c += g_hist[src * local_experts + tid];
                    counts[tid] = c;
                    plan_counts[tid] = c;
                    q = (c + 15u) >> 4u;
#if WEAVE_BM_TIER_MODE == 0
                    pad = (q == 0u) ? 0u : (((q + 3u) >> 2u) << 6u);
#else
                    pad = q << 4u;
#endif
                    plan_padded[tid] = pad;
                }
                uint32_t wsum = pad;
                wsum += __shfl_xor(wsum, 32, 64);
                wsum += __shfl_xor(wsum, 16, 64);
                wsum += __shfl_xor(wsum, 8, 64);
                wsum += __shfl_xor(wsum, 4, 64);
                wsum += __shfl_xor(wsum, 2, 64);
                wsum += __shfl_xor(wsum, 1, 64);
#if WEAVE_BM_TIER_MODE == 2
                const bool cap64_w0 = (wsum < 2560u);
#else
                const bool cap64_w0 = false;
#endif
                if (tid == 0u) *use_cap64_lds = cap64_w0 ? 1u : 0u;
                if (tid < local_experts) {
                    uint32_t t5[5];
                    if (cap64_w0) weave_compute_expert_tile_counts_cap64(q, t5);
                    else          weave_compute_expert_tile_counts(q, t5);
                    uint32_t nt = 0u;
                    #pragma unroll
                    for (unsigned b = 0u; b < 5u; ++b) {
                        plan_tiles[tid * 5u + b] = t5[b];
                        nt += t5[b];
                    }
                    exp_tiles[tid] = nt;
                }
            }
            weave_4wave_barrier_65440();
            const bool cap64_mode = (*use_cap64_lds != 0u);

