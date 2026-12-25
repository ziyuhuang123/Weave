// A complete 64-lane wave participates in every call. Lane 0 exclusively owns
// all mutable SQ/CQ/credit state; lanes 0..31 each publish four aligned dwords
// of the 128-byte SQE. The wave joins before the owner rings the SQ doorbell.
__device__ __forceinline__ bool post_one(
        Runtime& rt, int d, Channel channel, U64 src, U64 dst,
        uint32_t bytes, bool is_flag, U64 value, int* d_err) {
    Queue& q = rt.peer[d].q[channel];
    const int lane = threadIdx.x & 63;
    bool ok = true;
    uint32_t slot = 0, id = 0, osn = 0;
    if (lane == 0) {
        if (!bytes || bytes > MN_GDA_MESH_SLICE) {
            set_failure(rt, q, d_err, -7105);
            ok = false;
        }
        if (ok && is_flag) {
            if (!drain(rt, d, channel, d_err)) {
                ok = false;
            } else {
                const unsigned source_index = static_cast<unsigned>(q.posted & (kWindow - 1u));
                U64* cell = reinterpret_cast<U64*>(rt.tx_flags +
                    static_cast<size_t>((static_cast<unsigned>(d) * CHANNELS + channel) * kWindow + source_index) * 8u);
                *cell = value;
                src = reinterpret_cast<U64>(cell);
                bytes = 8u;
            }
        }
        if (ok) {
            const U64 begin = rt.arena_base;
            const U64 end = begin + rt.arena_bytes;
            const U64 rbegin = rt.peer_arena[d];
            const U64 rend = rbegin + rt.arena_bytes;
            if (src < begin || src > end - bytes || dst < rbegin || dst > rend - bytes ||
                (src >> 48) || (dst >> 48)) {
                set_failure(rt, q, d_err, -7106);
                ok = false;
            }
        }
        if (ok) {
            const long long start = clock64();
            while (!can_post(q)) {
                const int rc = poll_cq_once(rt, q, d_err);
                if (rc < 0) {
                    ok = false;
                    break;
                }
                if (!rc) {
                    if (clock64() - start > 120000000000LL) {
                        set_failure(rt, q, d_err, -7107);
                        ok = false;
                        break;
                    }
                    __builtin_amdgcn_s_sleep(6);
                }
            }
        }
        if (ok) {
            const U64 sequence = allocate_sequence(q);
            if (!sequence) {
                set_failure(rt, q, d_err, -7108);
                ok = false;
            } else {
                id = tag_for(sequence);
                slot = q.sq_tail;
                osn = q.osn;
                q.osn = (q.osn + 1u) & 0x7fffu;
            }
        }
    }
    ok = __builtin_amdgcn_readfirstlane(ok ? 1 : 0) != 0;
    if (!ok) return false;
    // Lane 0 may redirect a flag request to its private tx_flags cell and
    // shorten it to 8 bytes.  Publish those owner-local values before the
    // other 31 lanes encode their SQE words.
    src = static_cast<U64>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(src))) |
          (static_cast<U64>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(src >> 32))) << 32);
    dst = static_cast<U64>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(dst))) |
          (static_cast<U64>(__builtin_amdgcn_readfirstlane(static_cast<uint32_t>(dst >> 32))) << 32);
    bytes = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(bytes));
    slot = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(slot));
    id = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(id));
    osn = static_cast<uint32_t>(__builtin_amdgcn_readfirstlane(osn));

    if (lane < 32u) {
        volatile uint32_t* sqe = q.sq + static_cast<size_t>(slot) * 32u + static_cast<size_t>(lane) * 4u;
        #pragma clang loop unroll(disable)
        for (uint32_t i = 0; i < 4u; ++i) {
            const uint32_t word = lane * 4u + i;
            sqe[i] = sqe_word(q, word, id, osn, src, dst, bytes, slot);
        }
    }
    publish_single_lane();   // every participating lane publishes its stores
    wave_join();
    if (lane == 0) {
        q.sq_tail = (slot + 1u) & (q.sq_count - 1u);
        ring_sq_doorbell(q);
    }
    wave_join();
    return true;
}

__device__ __forceinline__ bool peer_present(const Runtime* rt, int d, int ranks) {
    if (!rt || !rt->enabled || d < 0 || d >= ranks || d >= kMaxRanks) return false;
    for (unsigned c = 0; c < CHANNELS; ++c)
        if (rt->peer[d].q[c].sq == nullptr) return false;
    return true;
}

// Called only by the single owner lane for this peer/channel.
__device__ MN_GDA_POST_ATTR bool post(
        const void* opaque_rt, int d, Channel channel, U64 src, U64 dst,
        uint32_t bytes, bool is_flag, U64 value, int* d_err) {
    // Cooperative SQE construction requires every lane of one gfx942 wave.
    // Reject a partial-wave call before any queue state or SQE bytes change.
    if (__ballot(1) != ~0ULL) {
        if (d_err) atomicExch(d_err, -7100);
        return false;
    }
    Runtime& rt = *const_cast<Runtime*>(reinterpret_cast<const Runtime*>(opaque_rt));
    if (!peer_present(&rt, d, rt.ranks) || channel >= CHANNELS) return false;
    if (is_flag) return post_one(rt, d, channel, 0, dst, 8, true, value, d_err);
    for (uint32_t off = 0; off < bytes; off += MN_GDA_MESH_SLICE) {
        const uint32_t len = min(MN_GDA_MESH_SLICE, bytes - off);
        if (!post_one(rt, d, channel, src + off, dst + off, len, false, 0, d_err))
            return false;
    }
    return true;
}


// ---------------------------------------------------------------------------
// EP16 megakernel scalar posting path.
//
// The generic post() above assumes a full 64-lane wave because post_one()
// distributes the 32 SQE dwords over lanes 0..31.  The EP16 kernel calls the
// transport from only the first CTA of each peer/channel while the carrier's
// 80-CTA grid is resident.  Marking that wave-wide helper noinline forced the
// carrier kernel to reserve a scratch frame and spilled four uniform values.
//
// These entry points perform the same queue protocol from lane 0.  The 128-byte
// SQE is written serially by that lane; EP16's 32 posting CTAs are not on
// the GEMM critical path.  Keeping the routine force-inlined and scalar makes
// the complete kernel compile with zero SGPR spill and zero scratch, matching
// the amdser2 carrier resource envelope.  The data and flag WRs remain on the
// same QP, so the trailing flag is ordered after the payload.
__device__ __forceinline__ int poll_cq_scalar(
        Runtime& rt, Queue& q, int* d_err) {
    const volatile uint8_t* c = q.cq + static_cast<size_t>(q.cq_head) * 64u;
    if ((c[63] & 1u) == q.cq_phase) return 0;
    __threadfence_system();
    const uint32_t w0 = cqe_word(c);
    const uint32_t w1 = cqe_word(c + 4u);
    const uint32_t status = w0 & 255u;
    const uint32_t qpid = w0 >> 8;
    const uint32_t id = w1 & 65535u;
    const uint32_t opcode = (w1 >> 16) & 255u;
    if (status || qpid != q.qpid || opcode != MN_GDA_MESH_OPCODE) {
        #pragma clang loop unroll(disable)
        for (int i = 0; i < 16; ++i) q.last_cqe[i] = cqe_word(c + i * 4);
        set_failure(rt, q, d_err, -7101);
        return -1;
    }
    const U64 sequence = sequence_for(q, id);
    if (!sequence || sequence <= q.retired || q.posted - sequence >= kWindow) {
        #pragma clang loop unroll(disable)
        for (int i = 0; i < 16; ++i) q.last_cqe[i] = cqe_word(c + i * 4);
        set_failure(rt, q, d_err, -7102);
        return -1;
    }
    const unsigned index = static_cast<unsigned>((sequence - 1u) & (kWindow - 1u));
    bool mismatch = false;
    if (!q.copies[index]) {
        #pragma clang loop unroll(disable)
        for (int i = 0; i < 16; ++i) {
            const uint32_t word = cqe_word(c + i * 4) &
                                  (i == 15 ? ~(1u << 24) : ~0u);
            q.first_cqe[index][i] = word;
        }
    } else {
        #pragma clang loop unroll(disable)
        for (int i = 0; i < 16; ++i) {
            const uint32_t word = cqe_word(c + i * 4) &
                                  (i == 15 ? ~(1u << 24) : ~0u);
            mismatch |= q.first_cqe[index][i] != word;
        }
        if (mismatch) {
            #pragma clang loop unroll(disable)
            for (int i = 0; i < 16; ++i) q.last_cqe[i] = cqe_word(c + i * 4);
            set_failure(rt, q, d_err, -7103);
            return -1;
        }
    }
    const int accepted = complete_tag(q, id);
    if (accepted < 0) {
        set_failure(rt, q, d_err, -7102);
        return -1;
    }
    if (accepted) ++q.unique_cqes;
    else ++q.duplicate_cqes;
    q.cq_head = (q.cq_head + 1u) & (q.cq_count - 1u);
    q.cq_tail = (q.cq_tail + 1u) & (q.cq_count - 1u);
    if (!q.cq_head) q.cq_phase ^= 1u;
    __threadfence_system();
    *q.cq_db = q.cq_tail;
    __builtin_amdgcn_s_waitcnt(0);
    return 1;
}

__device__ __forceinline__ bool drain_scalar(
        Runtime& rt, int d, Channel channel, int* d_err,
        TracePhase phase = DISPATCH) {
    Queue& q = rt.peer[d].q[channel];
    const long long start = clock64();
    q.trace_drain_start[phase] = trace_stamp_1p85ghz();
    while (q.retired != q.posted) {
        const int rc = poll_cq_scalar(rt, q, d_err);
        if (rc < 0) return false;
        if (rc > 0 && !q.trace_first_cqe[phase])
            q.trace_first_cqe[phase] = trace_stamp_1p85ghz();
        if (!rc) {
            if (clock64() - start > 120000000000LL) {
                set_failure(rt, q, d_err, -7104);
                return false;
            }
            __builtin_amdgcn_s_sleep(6);
        }
    }
    q.trace_all_cqe[phase] = trace_stamp_1p85ghz();
    return true;
}

__device__ __forceinline__ void publish_sq_scalar(
        Queue& q, TracePhase phase = DISPATCH) {
    const U64 publish_begin = trace_stamp_1p85ghz();
    publish_single_lane();
    const U64 doorbell_begin = trace_stamp_1p85ghz();
    ring_sq_doorbell(q);
    const U64 doorbell_end = trace_stamp_1p85ghz();
    q.trace_doorbell_cycles[phase] +=
        (doorbell_begin - publish_begin) + (doorbell_end - doorbell_begin);
    if (!q.trace_first_doorbell[phase])
        q.trace_first_doorbell[phase] = doorbell_end;
    q.trace_last_doorbell[phase] = doorbell_end;
    q.trace_last_post[phase] = doorbell_end;
}

template <bool Publish = true>
__device__ __forceinline__ bool post_one_data_scalar(
        Runtime& rt, int d, Channel channel, U64 src, U64 dst,
        uint32_t bytes, int* d_err, TracePhase phase = DISPATCH,
        bool is_flag = false) {
    Queue& q = rt.peer[d].q[channel];
    if (!bytes || bytes > MN_GDA_MESH_SLICE) {
        set_failure(rt, q, d_err, -7105);
        return false;
    }
    const U64 begin = rt.arena_base;
    const U64 end = begin + rt.arena_bytes;
    const U64 rbegin = rt.peer_arena[d];
    const U64 rend = rbegin + rt.arena_bytes;
    if (src < begin || src > end - bytes || dst < rbegin || dst > rend - bytes ||
        (src >> 48) || (dst >> 48)) {
        set_failure(rt, q, d_err, -7106);
        return false;
    }
    const long long start = clock64();
    while (!can_post(q)) {
        const int rc = poll_cq_scalar(rt, q, d_err);
        if (rc < 0) return false;
        if (!rc) {
            if (clock64() - start > 120000000000LL) {
                set_failure(rt, q, d_err, -7107);
                return false;
            }
            __builtin_amdgcn_s_sleep(6);
        }
    }
    if (!q.trace_first_post[phase])
        q.trace_first_post[phase] = trace_stamp_1p85ghz();
    const U64 sequence = allocate_sequence(q);
    if (!sequence) {
        set_failure(rt, q, d_err, -7108);
        return false;
    }
    if (is_flag) q.tx_flag_bytes[phase] += bytes;
    else q.tx_payload_bytes[phase] += bytes;
    const uint32_t id = tag_for(sequence);
    const uint32_t slot = q.sq_tail;
    const uint32_t osn = q.osn;
    q.osn = (q.osn + 1u) & 0x7fffu;
    volatile uint32_t* sqe = q.sq + static_cast<size_t>(slot) * 32u;
    // Report both CPU-side-equivalent spans on the same 1.85 GHz
    // s_memrealtime axis as every other trace stamp.  clock64() is
    // wave-local and must never be mixed into the cross-CTA timeline.
    const U64 sqe_begin = trace_stamp_1p85ghz();
    #pragma clang loop unroll(disable)
    for (uint32_t word = 0; word < 32u; ++word)
        sqe[word] = sqe_word(q, word, id, osn, src, dst, bytes, slot);
    if constexpr (Publish) {
        publish_single_lane();
        const U64 sqe_end = trace_stamp_1p85ghz();
        q.trace_sqe_cycles[phase] += sqe_end - sqe_begin;
        q.sq_tail = (slot + 1u) & (q.sq_count - 1u);
        const U64 doorbell_begin = trace_stamp_1p85ghz();
        ring_sq_doorbell(q);
        const U64 doorbell_end = trace_stamp_1p85ghz();
        q.trace_doorbell_cycles[phase] += doorbell_end - doorbell_begin;
        const U64 doorbell_done = trace_stamp_1p85ghz();
        if (!q.trace_first_doorbell[phase])
            q.trace_first_doorbell[phase] = doorbell_done;
        q.trace_last_doorbell[phase] = doorbell_done;
        q.trace_last_post[phase] = doorbell_done;
    } else {
        const U64 sqe_end = trace_stamp_1p85ghz();
        q.trace_sqe_cycles[phase] += sqe_end - sqe_begin;
        q.sq_tail = (slot + 1u) & (q.sq_count - 1u);
    }
    return true;
}

__device__ __forceinline__ bool post_data_scalar(
        Runtime& rt, int d, Channel channel, U64 src, U64 dst,
        uint32_t bytes, int* d_err, TracePhase phase = DISPATCH) {
    if (!peer_present(&rt, d, rt.ranks) || channel >= CHANNELS) return false;
    for (uint32_t off = 0; off < bytes; off += MN_GDA_MESH_SLICE) {
        const uint32_t len = min(MN_GDA_MESH_SLICE, bytes - off);
        if (!post_one_data_scalar<true>(rt, d, channel, src + off, dst + off,
                                        len, d_err, phase))
            return false;
    }
    return true;
}

template <bool Publish = true>
__device__ __forceinline__ bool post_flag_scalar(
        Runtime& rt, int d, Channel channel, U64 dst, U64 value, int* d_err,
        TracePhase phase = DISPATCH) {
    if (!peer_present(&rt, d, rt.ranks) || channel >= CHANNELS) return false;
    Queue& q = rt.peer[d].q[channel];
    // RC ordering makes this flag visible only after every earlier payload WR
    // on this QP has completed at the receiver.  Do not insert a host-visible
    // drain here: the caller either drained payload first (preflight) or posts
    // the flag back-to-back and drains payload+flag together (megakernel).
    const unsigned source_index = static_cast<unsigned>(q.posted & (kWindow - 1u));
    U64* cell = reinterpret_cast<U64*>(rt.tx_flags +
        static_cast<size_t>((static_cast<unsigned>(d) * CHANNELS + channel) *
                            kWindow + source_index) * 8u);
    *cell = value;
    // post_one_data_scalar advances all-doorbell timestamps.  Preserve the
    // final payload doorbell separately so the ready publication segment is
    // flag_doorbell - last_post and the post-marker CQ wait is
    // all_cqe - flag_doorbell.
    const U64 final_payload_doorbell = q.trace_last_post[phase];
    const bool ok = post_one_data_scalar<Publish>(
        rt, d, channel, reinterpret_cast<U64>(cell), dst, 8u, d_err, phase,
        true);
    if constexpr (Publish) {
        if (ok) {
            q.trace_last_post[phase] = final_payload_doorbell;
            q.trace_flag_post[phase] = q.trace_last_doorbell[phase];
            q.trace_flag_doorbell[phase] = q.trace_last_doorbell[phase];
        }
    }
    return ok;
}


// Fixed-size global-memory command block used by the EP16 CTA-owned posting
// lane.  Keeping all arguments in one volatile record lets the noinline device
// calls above compile without spilling the carrier's uniform state.  Each CTA
// has a private record in Ep16MegaFront::post_ops.
struct alignas(32) PostOp {
    U64 rt;
    U64 src;
    U64 dst;
    U64 value;
    int* d_err;
    uint32_t bytes;
    uint32_t peer;
    uint32_t channel;
    uint32_t status;
    uint32_t reserved0;
    uint32_t reserved1;
};
static_assert(sizeof(PostOp) == 64, "PostOp ABI");

__device__ __attribute__((noinline)) void post_one_op(volatile PostOp* op) {
    Runtime& rt = *reinterpret_cast<Runtime*>((void*)(uintptr_t)op->rt);
    const bool ok = post_one_data_scalar<false>(
        rt, (int)op->peer, static_cast<Channel>(op->channel),
        op->src, op->dst, op->bytes, op->d_err,
        static_cast<TracePhase>(op->reserved0));
    op->status = ok ? 1u : 0u;
}

__device__ __attribute__((noinline)) void post_publish_op(volatile PostOp* op) {
    Runtime& rt = *reinterpret_cast<Runtime*>((void*)(uintptr_t)op->rt);
    const int peer = (int)op->peer;
    const Channel channel = static_cast<Channel>(op->channel);
    Queue& q = rt.peer[peer].q[channel];
    publish_sq_scalar(q, static_cast<TracePhase>(op->reserved0));
    op->status = 1u;
}

