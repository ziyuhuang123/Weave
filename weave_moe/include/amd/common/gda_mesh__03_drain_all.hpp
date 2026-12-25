__device__ __attribute__((noinline)) void post_flag_op(volatile PostOp* op) {
    Runtime& rt = *reinterpret_cast<Runtime*>((void*)(uintptr_t)op->rt);
    const int peer = (int)op->peer;
    const Channel channel = static_cast<Channel>(op->channel);
    const TracePhase phase = static_cast<TracePhase>(op->reserved0);
    bool ok = post_flag_scalar<false>(
        rt, peer, channel, op->dst, op->value, op->d_err, phase);
    if (ok) {
        Queue& q = rt.peer[peer].q[channel];
        publish_sq_scalar(q, phase);
        q.trace_flag_post[phase] = q.trace_last_doorbell[phase];
        q.trace_flag_doorbell[phase] = q.trace_last_doorbell[phase];
    }
    op->status = ok ? 1u : 0u;
}

__device__ __attribute__((noinline)) void post_drain_op(volatile PostOp* op) {
    Runtime& rt = *reinterpret_cast<Runtime*>((void*)(uintptr_t)op->rt);
    const bool ok = drain_scalar(
        rt, (int)op->peer, static_cast<Channel>(op->channel), op->d_err,
        static_cast<TracePhase>(op->reserved0));
    op->status = ok ? 1u : 0u;
}

__device__ __forceinline__ bool drain_all(const void* opaque_rt, int ranks, int* d_err) {
    if (!opaque_rt) return true;
    Runtime& rt = *const_cast<Runtime*>(reinterpret_cast<const Runtime*>(opaque_rt));
    for (int d = 0; d < ranks && d < kMaxRanks; ++d) {
        if (!peer_present(&rt, d, ranks)) continue;
        for (unsigned c = 0; c < CHANNELS; ++c)
            if (!drain(rt, d, static_cast<Channel>(c), d_err)) return false;
    }
    return true;
}

#ifndef EP16_GDA_DEVICE_ONLY
namespace host_detail {

struct MappingKey {
    uintptr_t page;
    bool operator<(const MappingKey& rhs) const { return page < rhs.page; }
};
struct Mapping {
    uintptr_t end;
    unsigned flags;
    unsigned references;
    std::map<int, void*> device_pages;
};

inline std::mutex& mapping_mutex() { static std::mutex m; return m; }
inline std::map<MappingKey, Mapping>& mappings() {
    static std::map<MappingKey, Mapping> m;
    return m;
}

[[noreturn]] inline void fail(const char* what, const char* detail = nullptr) {
    std::fprintf(stderr, "[gda-mesh] FATAL rank=%d gpu=%d %s%s%s\n",
                 -1, -1, what, detail ? ": " : "", detail ? detail : "");
    std::fflush(stderr);
    std::fflush(stdout);
    std::_Exit(1);
}

inline void check(hipError_t rc, const char* what) {
    if (rc != hipSuccess) {
        char detail[256];
        std::snprintf(detail, sizeof(detail), "%s (%d)", hipGetErrorString(rc), static_cast<int>(rc));
        fail(what, detail);
    }
}

inline void* map_range(void* host, size_t bytes, unsigned flags, int gpu, const char* what) {
    if (!host || !bytes) fail("empty GDA mapping range", what);
    constexpr uintptr_t kPage = 4096;
    const uintptr_t begin = reinterpret_cast<uintptr_t>(host);
    const uintptr_t first = begin & ~(kPage - 1u);
    const uintptr_t end0 = begin + bytes;
    if (end0 < begin || end0 > UINTPTR_MAX - (kPage - 1u))
        fail("GDA mapping range overflow", what);
    const uintptr_t end = (end0 + kPage - 1u) & ~(kPage - 1u);
    std::lock_guard<std::mutex> lock(mapping_mutex());
    auto& mm = mappings();
    auto it = mm.upper_bound(MappingKey{first});
    if (it != mm.begin()) {
        auto previous = std::prev(it);
        if (previous->second.end > first) it = previous;
    }
    if (it != mm.end() && it->first.page < end) {
        if (it->second.flags != flags || first < it->first.page || end > it->second.end)
            fail("conflicting or partial GDA HIP host registration", what);
        ++it->second.references;
    } else {
        errno = 0;
        const hipError_t rc = hipHostRegister(reinterpret_cast<void*>(first), end - first, flags);
        check(rc, "hipHostRegister(GDA provider page)");
        it = mm.emplace(MappingKey{first}, Mapping{end, flags, 1u, {}}).first;
    }
    auto dit = it->second.device_pages.find(gpu);
    if (dit == it->second.device_pages.end()) {
        void* dev = nullptr;
        check(hipHostGetDevicePointer(&dev, reinterpret_cast<void*>(it->first.page), 0),
              "hipHostGetDevicePointer(GDA provider page)");
        if (!dev) fail("null GDA device mapping", what);
        dit = it->second.device_pages.emplace(gpu, dev).first;
    }
    return static_cast<uint8_t*>(dit->second) + (begin - it->first.page);
}

inline bool fits_48bit(U64 base, U64 bytes) {
    constexpr U64 kLimit = 1ull << 48;
    return bytes && base < kLimit && bytes <= kLimit - base;
}

} // namespace host_detail

inline HostResources* prepare_rank(
        int rank, int gpu, int npr, int ranks,
        char* arena, size_t arena_bytes, struct ibv_mr* arena_mr,
        U64 tx_flags_offset, const PeerSpec* specs, int nspec) {
    if (ranks < 2 || ranks > kMaxRanks || npr < 1 || npr > ranks || ranks % npr)
        host_detail::fail("invalid rank/NPR for GDA mesh");
    if (!arena || !arena_bytes || !arena_mr || !specs || nspec <= 0)
        host_detail::fail("missing GDA mesh host resources");
    if (!host_detail::fits_48bit(reinterpret_cast<U64>(arena), arena_bytes) ||
        arena_mr->lkey > 0x1ffffu)
        host_detail::fail("local arena or lkey exceeds fic2 SQE field width");
    auto* hr = new HostResources{};
    hr->rank = rank;
    hr->gpu = gpu;
    host_detail::check(hipMalloc(&hr->runtime, sizeof(Runtime)), "hipMalloc(GDA mesh runtime)");
    host_detail::check(hipMemset(hr->runtime, 0, sizeof(Runtime)), "hipMemset(GDA mesh runtime)");
    Runtime host{};
    host.magic = 0x4744414eu;
    host.enabled = 1u;
    host.rank = rank;
    host.npr = npr;
    host.ranks = ranks;
    host.channels = CHANNELS;
    host.arena_base = reinterpret_cast<U64>(arena);
    host.arena_bytes = arena_bytes;
    host.tx_flags = reinterpret_cast<U64>(arena + tx_flags_offset);
    for (int i = 0; i < nspec; ++i) {
        const PeerSpec& s = specs[i];
        if (s.peer < 0 || s.peer >= ranks || s.peer == rank || s.channel >= CHANNELS ||
            !s.qp || !s.cq || !s.ah || !s.sq_ring || !s.cq_ring ||
            !s.sq_tail_reg || !s.cq_tail_reg || !s.sq_count || !s.cq_count ||
            s.initial_sq_tail >= s.sq_count || !s.peer_arena ||
            s.peer_rkey > 0xffffffu || s.qp->qp_num > 0xffffffu ||
            s.ah->cid > 0xffffffu)
            host_detail::fail("invalid GDA mesh peer specification");
        if (!host_detail::fits_48bit(s.peer_arena, arena_bytes))
            host_detail::fail("peer arena exceeds fic2 48-bit address field");
        if ((s.sq_count & (s.sq_count - 1u)) ||
            (s.cq_count & (s.cq_count - 1u)) || s.sq_count <= kWindow ||
            s.sq_count > 65536u || s.cq_count <= 2u * kWindow)
            host_detail::fail("caller-owned FIC2 SQ/CQ rings are invalid");
        std::vector<uint8_t> fresh(static_cast<size_t>(s.cq_count) * 64u);
        host_detail::check(
            hipMemcpy(fresh.data(), s.cq_ring,
                      fresh.size(), hipMemcpyDeviceToHost),
            "hipMemcpy(FIC2 CQ takeover check)");
        for (unsigned slot = 0; slot < s.cq_count; ++slot)
            if (fresh[static_cast<size_t>(slot) * 64u + 63u] & 1u)
                host_detail::fail("GDA CQ is not empty at takeover");
        Queue q{};
        q.sq = s.sq_ring;
        q.cq = s.cq_ring;
        q.sq_db = static_cast<volatile uint64_t*>(host_detail::map_range(
            s.sq_tail_reg, sizeof(uint64_t),
            hipHostRegisterMapped | hipHostRegisterIoMemory, gpu, "SQ-doorbell"));
        q.cq_db = static_cast<volatile uint32_t*>(host_detail::map_range(
            s.cq_tail_reg, sizeof(uint32_t),
            hipHostRegisterMapped | hipHostRegisterIoMemory, gpu, "CQ-doorbell"));
        q.sq_count = s.sq_count;
        q.cq_count = s.cq_count;
        q.qpid = s.qp->qp_num;
        q.lkey = arena_mr->lkey;
        q.rkey = s.peer_rkey;
        for (unsigned mc = 0; mc < 16u; ++mc) {
            q.lkey_chunks[mc] = s.lkey_chunks[mc] ? s.lkey_chunks[mc] : q.lkey;
            q.rkey_chunks[mc] = s.rkey_chunks[mc] ? s.rkey_chunks[mc] : q.rkey;
        }
        q.cid = s.ah->cid;
        q.osn = 0u;
        q.sq_tail = s.initial_sq_tail;
        q.cq_head = q.cq_tail = q.cq_phase = 0u;
        host.peer[s.peer].q[s.channel] = q;
        host.peer_arena[s.peer] = s.peer_arena;
        std::printf("[gda-mesh] rank=%d peer=%d channel=%u qpn=%u sq=%u cq=%u "
                    "initial_sq_tail=%u status=GPU-owned-data-plane\n",
                    rank, s.peer, static_cast<unsigned>(s.channel), q.qpid,
                    q.sq_count, q.cq_count, q.sq_tail);
    }
    host_detail::check(hipMemcpy(hr->runtime, &host, sizeof(host), hipMemcpyHostToDevice),
                       "hipMemcpy(GDA mesh runtime)");
    std::fflush(stdout);
    return hr;
}

inline void release_mappings() {
    std::lock_guard<std::mutex> lock(host_detail::mapping_mutex());
    auto& mm = host_detail::mappings();
    std::fprintf(stderr,
                 "[gda-mesh-close] stage=unregister_batch_begin mappings=%zu\n",
                 mm.size());
    std::fflush(stderr);
    size_t index = 0;
    for (const auto& item : mm) {
        std::fprintf(stderr,
                     "[gda-mesh-close] stage=unregister_begin index=%zu page=%p "
                     "end=0x%zx flags=%u\n",
                     index, reinterpret_cast<void*>(item.first.page),
                     static_cast<size_t>(item.second.end), item.second.flags);
        std::fflush(stderr);
        errno = 0;
        const hipError_t rc = hipHostUnregister(reinterpret_cast<void*>(item.first.page));
        std::fprintf(stderr,
                     "[gda-mesh-close] stage=unregister_end index=%zu page=%p "
                     "rc=%d errno=%d\n",
                     index, reinterpret_cast<void*>(item.first.page),
                     static_cast<int>(rc), errno);
        std::fflush(stderr);
        if (rc != hipSuccess) {
            std::fprintf(stderr, "[gda-mesh] WARN hipHostUnregister rc=%d %s\n",
                         static_cast<int>(rc), hipGetErrorString(rc));
            std::fflush(stderr);
        }
        ++index;
    }
    mm.clear();
    std::fprintf(stderr,
                 "[gda-mesh-close] stage=unregister_batch_end mappings=%zu\n",
                 index);
    std::fflush(stderr);
}

inline bool report(HostResources* hr, int* d_err, int rank) {
    if (!hr || !hr->runtime) return true;
    Runtime snapshot{};
    if (hipMemcpy(&snapshot, hr->runtime, sizeof(snapshot), hipMemcpyDeviceToHost) != hipSuccess)
        return false;
    bool ok = snapshot.magic == 0x4744414eu;
    for (int d = 0; d < snapshot.ranks; ++d) {
        for (unsigned c = 0; c < CHANNELS; ++c) {
            const Queue& q = snapshot.peer[d].q[c];
            if (!q.sq) continue;
            const bool good = !q.error && q.posted == q.retired &&
                              q.unique_cqes == q.posted &&
                              q.duplicate_cqes == q.posted;
            ok = ok && good;
            std::printf("[gda-mesh] rank=%d peer=%d channel=%u posted=%llu retired=%llu "
                        "unique=%llu duplicate=%llu error=%u %s\n",
                        rank, d, c, static_cast<unsigned long long>(q.posted),
                        static_cast<unsigned long long>(q.retired),
                        static_cast<unsigned long long>(q.unique_cqes),
                        static_cast<unsigned long long>(q.duplicate_cqes), q.error,
                        good ? "PASS" : "FAIL");
        }
    }
    if (d_err) std::printf("[gda-mesh] rank=%d d_err=%d transport=%s\n",
                           rank, *d_err, ok ? "PASS" : "FAIL");
    return ok && snapshot.failed == 0;
}

#endif  // EP16_GDA_DEVICE_ONLY host-only QP/CQ setup and reporting

} // namespace mn_gda_mesh
