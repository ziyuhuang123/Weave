// ---------------------------------------------------------------------------
static inline int ep16_turbo_build_rx(const Ep16TurboShape& s,
                                      const Ep16ArenaLayout& L,
                                      const Ep16ScratchLayout& S,
                                      const Ep16TurboBases& b,
                                      Ep16RxJob* out, uint32_t out_cap) {
  if (out_cap < S.rx_total) return -1;
  const uint64_t cap = s.capacity;
  const uint64_t MR = L.meta_region_bytes;
  const uint64_t PROG = sizeof(V809SourceProgress);
  const uint32_t ob = ep16t_other_node_base(s);
  const uint32_t K = ep16t_slot_chunk(s);
  const uint32_t nchunk = ep16t_nchunk(s);
  const bool chunked = K > 1u;
  const uint64_t a_recv_meta = ep16t_a(b, L, EP16_AR_RECV_META);
  const uint64_t a_recv_prog = ep16t_a(b, L, EP16_AR_RECV_PROGRESS);
  const uint64_t a_recv_rdy = ep16t_a(b, L, EP16_AR_RECV_PAYLOAD_READY);
  const uint64_t a_f_pay = ep16t_a(b, L, EP16_AR_NIC_PAYLOAD_FLAG);
  const uint64_t a_f_ret = ep16t_a(b, L, EP16_AR_NIC_RETURN_FLAG);
  const uint64_t a_f_node = ep16t_a(b, L, EP16_AR_NIC_NODE_FLAG);
  uint32_t n = 0;
#ifdef WEAVE_V41_DEDUP
  if (s.mode == 2u) {
    for (uint32_t i = 0; i < S.rx_total; ++i) { Ep16RxJob z{}; out[i] = z; }
    const uint32_t owner_peer = s.rank & 7u;
    const uint32_t R = ob + owner_peer;
    const uint32_t K41 = ep16t_v41_kdisp(s.node_tokens);
    const uint32_t nch = ep16t_v41_nchunks(s);
    const uint64_t a_f_meta = ep16t_a(b, L, EP16_AR_NIC_META_FLAG);
    const uint64_t s_nrr = ep16t_s(b, S, EP16_SC_NODE_RECV_READY);
    // 1. Partner meta flag
    out[n].flag = a_f_meta + (uint64_t)R * 8ull;
    out[n].publish = a_recv_prog + (uint64_t)R * PROG;
    out[n].value = V809_PROGRESS_MAGIC;
    out[n].reserved = 1u | ((uint32_t)EP16_TIER_LOCAL_READY << EP16_RXJ_TIER_SHIFT) | ((R & 0xffu) << 24);
    ++n;
    // 2. Partner 1.0x dispatch chunk flags
    for (uint32_t cj = 0; cj < nch; ++cj) {
      const uint64_t t0 = (uint64_t)cj * K41;
      out[n].flag = a_f_pay + ((uint64_t)R * cap + t0) * 8ull;
      out[n].publish = a_recv_rdy + ((uint64_t)R * cap + t0) * 4ull;
      out[n].value = 1u;
      out[n].reserved = 1u | ((uint32_t)EP16_TIER_REMOTE_PRIMARY << EP16_RXJ_TIER_SHIFT) | ((R & 0xffu) << 24);
      out[n].index = (uint32_t)t0;
      ++n;
    }
    // 3. Partner 1.0x Mode-2 return chunk flags
    for (uint32_t cj = 0; cj < nch; ++cj) {
      const uint64_t t0 = (uint64_t)cj * K41;
      const uint64_t ln = (K41 < (s.node_tokens - t0)) ? K41 : (s.node_tokens - t0);
      out[n].flag = a_f_node + t0 * 8ull;
      out[n].publish = s_nrr + t0 * 4ull;
      out[n].value = 1u;
      out[n].reserved = ((uint32_t)ln & EP16_RXJ_COUNT_MASK) | ((uint32_t)EP16_TIER_LOCAL_COPY << EP16_RXJ_TIER_SHIFT);
      out[n].index = (uint32_t)t0;
      ++n;
    }
    if (n != S.rx_total) return -4;
    return 0;
  }
#endif
  for (uint32_t p = 0; p < 8u; ++p) {
    const uint32_t src = ob + p;
    out[n].flag = ep16t_a(b, L, EP16_AR_NIC_META_FLAG) + (uint64_t)src * 8ull;
    out[n].publish = a_recv_prog + src * PROG;
    out[n].value = V809_PROGRESS_MAGIC;
    out[n].reserved = 1u | ((uint32_t)EP16_TIER_LOCAL_READY << EP16_RXJ_TIER_SHIFT);
    ++n;
  }
  for (uint32_t p = 0; p < 8u; ++p) {
    const uint32_t src = ob + p;
    const uint64_t hdr = a_recv_meta + (uint64_t)src * MR;
    const uint64_t gate = a_recv_prog + (uint64_t)src * PROG;
    if (chunked) {
      for (uint32_t cj = 0; cj < nchunk; ++cj) {
        const uint64_t s0 = (uint64_t)cj * K;
        out[n].flag = a_f_pay + (src * cap + s0) * 8ull;
        out[n].publish = a_recv_rdy + (src * cap + s0) * 4ull;
        out[n].value = 1u;
        out[n].reserved = (K & EP16_RXJ_COUNT_MASK) |
                          ((uint32_t)EP16_TIER_REMOTE_PRIMARY << EP16_RXJ_TIER_SHIFT) |
                          ((src & 0xffu) << 24);
        out[n].valid_count = hdr;
        out[n].count_ready = gate;
        out[n].index = (uint32_t)s0;
        out[n].count_target = V809_PROGRESS_MAGIC;
        ++n;
      }
    } else {
      for (uint64_t slot = 0; slot < cap; ++slot) {
        out[n].flag = a_f_pay + (src * cap + slot) * 8ull;
        out[n].publish = a_recv_rdy + (src * cap + slot) * 4ull;
        out[n].value = 1u;
        out[n].reserved = 1u |
                          ((uint32_t)EP16_TIER_REMOTE_PRIMARY << EP16_RXJ_TIER_SHIFT) |
                          ((src & 0xffu) << 24);
        out[n].valid_count = hdr;
        out[n].count_ready = gate;
        out[n].index = (uint32_t)slot;
        out[n].count_target = V809_PROGRESS_MAGIC;
        ++n;
      }
    }
  }
  if (s.mode != 2u) {
    const uint64_t s_bc = ep16t_s(b, S, EP16_SC_BUCKET_COUNT);
    const uint64_t s_pf = ep16t_s(b, S, EP16_SC_PLAN_FLAGS);
    const uint64_t a_ret_rdy = ep16t_a(b, L, EP16_AR_RETURN_READY);
    for (uint32_t p = 0; p < 8u; ++p) {
      const uint32_t prod = ob + p;
      for (uint64_t slot = 0; slot < cap; ++slot) {
        out[n].flag = a_f_ret + (prod * cap + slot) * 8ull;
        out[n].publish = a_ret_rdy + (prod * cap + slot) * 4ull;
        out[n].value = 1u;
        out[n].reserved = 1u | ((uint32_t)EP16_TIER_LOCAL_COPY << EP16_RXJ_TIER_SHIFT);
        out[n].valid_count = s_bc + prod * 4ull;
        out[n].count_ready = s_pf;
        out[n].index = (uint32_t)slot;
        out[n].count_target = 1u;
        ++n;
      }
    }
  } else {
    const uint64_t s_nrr = ep16t_s(b, S, EP16_SC_NODE_RECV_READY);
    if (chunked) {
      // One RDMA flag per chunk; the poller publishes exactly `reserved` words,
      // which the builder bakes as the true token count of the chunk.
      const uint32_t Kr = ep16t_ret_chunk(s);
      const uint32_t nnc = ep16t_nnodechunk(s);
      for (uint32_t cj = 0; cj < nnc; ++cj) {
        const uint64_t t0 = (uint64_t)cj * Kr;
        const uint64_t ln = (Kr < (s.node_tokens - t0)) ? Kr : (s.node_tokens - t0);
        out[n].flag = a_f_node + t0 * 8ull;
        out[n].publish = s_nrr + t0 * 4ull;
        out[n].value = 1u;
        out[n].reserved = ((uint32_t)ln & EP16_RXJ_COUNT_MASK) |
                          ((uint32_t)EP16_TIER_LOCAL_COPY << EP16_RXJ_TIER_SHIFT);
        out[n].index = (uint32_t)t0;
        ++n;
      }
    } else {
      const uint64_t s_nse = ep16t_s(b, S, EP16_SC_NODE_SEND_EXPECT);
      const uint64_t s_ones = ep16t_s(b, S, EP16_SC_ONES_WORD);
      for (uint64_t t = 0; t < s.node_tokens; ++t) {
        out[n].flag = a_f_node + t * 8ull;
        out[n].publish = s_nrr + t * 4ull;
        out[n].value = 1u;
        out[n].reserved = 1u | ((uint32_t)EP16_TIER_LOCAL_COPY << EP16_RXJ_TIER_SHIFT);
        out[n].valid_count = s_nse + t * 4ull;
        out[n].count_ready = s_ones;
        out[n].index = 0u;
        out[n].count_target = 1u;
        ++n;
      }
    }
  }
  if (n != S.rx_total) return -4;
  return 0;
}
// ---------------------------------------------------------------------------
// Plan validation.  Independent of the builder: re-derives only the address
// ranges and checks every descriptor against the EP16 transport rules.
// ---------------------------------------------------------------------------
struct Ep16PlanAudit {
  uint32_t tx_jobs;
  uint32_t rx_jobs;
  uint32_t tx_flag_jobs;        // descriptors carrying a trailing NIC flag
  uint32_t tx_pure_flag_jobs;   // bytes == 0 descriptors
  uint32_t tx_phase0;
  uint32_t tx_phase1;
  uint64_t tx_max_bytes;
  uint64_t tx_total_bytes;      // worst case: every slot used
  uint32_t worst_wr_per_qp;     // 128 KiB fragments + flags
  uint32_t errors;
  uint32_t first_error_code;
  uint32_t first_error_job;
};

static inline bool ep16t_in(uint64_t a, uint64_t base, uint64_t bytes, uint64_t n) {
  if (!base || n > bytes) return false;
  return a >= base && (a - base) <= (bytes - n);
}

static inline int ep16_turbo_audit_plan(const Ep16TurboShape& s,
                                        const Ep16ArenaLayout& L,
                                        const Ep16ScratchLayout& S,
                                        const Ep16TurboBases& b,
                                        const Ep16TxJob* tx,
                                        const Ep16RxJob* rx,
                                        Ep16PlanAudit* au) {
  Ep16PlanAudit a{};
  a.tx_jobs = S.tx_total;
  a.rx_jobs = S.rx_total;
  const uint64_t AB = L.total_bytes;
  const uint64_t SB = S.total_bytes;
  const uint32_t ob = ep16t_other_node_base(s);

  auto local_word = [&](uint64_t p) -> bool {
    if (!p) return false;
    if (p % 4ull) return false;
    const bool in_arena = ep16t_in(p, b.arena, AB, 4);
    const bool in_scratch = ep16t_in(p, b.scratch, SB, 4);
    return in_arena || in_scratch;
  };

  uint32_t wr_per_qp[32] = {0};

  for (uint32_t q = 0; q < 32u; ++q) {
    const uint32_t p = q >> 2u;
    const uint32_t R = ob + p;
    const uint64_t pa = b.arena_va[R];
    const Ep16TxJob* j = tx + S.tx_offset[q];
    uint32_t seen_phase1 = 0;
    for (uint32_t i = 0; i < S.tx_count[q]; ++i) {
      const Ep16TxJob& t = j[i];
      const uint32_t gid = S.tx_offset[q] + i;
      #define EP16T_BAD(code) do { ++a.errors; if (a.errors == 1u) { a.first_error_code = (code); a.first_error_job = gid; } } while (0)
      const bool chunked = (t.phase & EP16_TXJ_CHUNK_GATE) != 0u;
      const uint32_t ph = t.phase & EP16_TXJ_PHASE_MASK;
      if ((t.phase & ~(EP16_TXJ_CHUNK_GATE | EP16_TXJ_STATIC_SLOTS | EP16_TXJ_PHASE_MASK)) != 0u)
        EP16T_BAD(16);
      if (ph > 1u) EP16T_BAD(1);
      if (ph == 1u) seen_phase1 = 1u;
      else if (seen_phase1) EP16T_BAD(2);          // DISPATCH after RETURN
      if (chunked && (t.target == 0u || t.index >= s.capacity)) EP16T_BAD(17);
      const uint64_t span = chunked
          ? (uint64_t)t.bytes * (uint64_t)t.target : (uint64_t)t.bytes;
      if (t.bytes) {
        if (!ep16t_in(t.src, b.arena, AB, span)) EP16T_BAD(3);
        if (!ep16t_in(t.dst, pa, AB, span)) EP16T_BAD(4);
        if (span > AB) EP16T_BAD(5);
        a.tx_total_bytes += span;
        if (span > a.tx_max_bytes) a.tx_max_bytes = span;
      } else {
        ++a.tx_pure_flag_jobs;
        if (!t.remote_flag) EP16T_BAD(6);          // zero-byte, zero-flag: dead
      }
      if (t.remote_flag) {
        ++a.tx_flag_jobs;
        if (!ep16t_in(t.remote_flag, pa, AB, 8)) EP16T_BAD(7);
        if (t.remote_flag % 8ull) EP16T_BAD(8);
      }
      if (!t.ready) EP16T_BAD(9);                  // every turbo job is gated
      else if (!local_word(t.ready)) EP16T_BAD(10);
      if (t.valid_count) {
        if (!local_word(t.valid_count)) EP16T_BAD(11);
        if (!t.count_ready) EP16T_BAD(12);
        else if (!local_word(t.count_ready)) EP16T_BAD(13);
        if (!t.count_target) EP16T_BAD(14);
      } else if (t.count_ready) {
        EP16T_BAD(15);
      }
      if (ph == 0u) ++a.tx_phase0; else ++a.tx_phase1;
      // Exact 128 KiB / 64 MiB-clipped WR count for this descriptor.
      {
        const uint64_t pieces = span ? ep16t_wr_pieces(t.src - b.arena, t.dst - pa, span) : 0ull;
        wr_per_qp[q] += (uint32_t)pieces + (t.remote_flag ? 1u : 0u);
      }
    }
  }
  for (uint32_t q = 0; q < 32u; ++q)
    if (wr_per_qp[q] > a.worst_wr_per_qp) a.worst_wr_per_qp = wr_per_qp[q];

  for (uint32_t i = 0; i < S.rx_total; ++i) {
    const Ep16RxJob& r = rx[i];
    #define EP16T_BADR(code) do { ++a.errors; if (a.errors == 1u) { a.first_error_code = (code); a.first_error_job = i; } } while (0)
    const uint32_t rcnt = r.reserved & EP16_RXJ_COUNT_MASK;
    const uint32_t rtier = (r.reserved >> EP16_RXJ_TIER_SHIFT) & 0xffu;
    if (rtier > (uint32_t)EP16_TIER_LOCAL_COPY) EP16T_BADR(28);
    if (rcnt == 0u) EP16T_BADR(29);
    if (!ep16t_in(r.flag, b.arena, AB, 8)) EP16T_BADR(20);
    if (r.flag % 8ull) EP16T_BADR(21);
    if (!local_word(r.publish)) EP16T_BADR(22);
    if (!r.value) EP16T_BADR(23);
    if (r.valid_count) {
      if (!local_word(r.valid_count)) EP16T_BADR(24);
      if (!local_word(r.count_ready)) EP16T_BADR(25);
      if (!r.count_target) EP16T_BADR(26);
    } else if (r.count_ready) {
      EP16T_BADR(27);
    }
    #undef EP16T_BADR
  }
  #undef EP16T_BAD
  if (au) *au = a;
  return a.errors ? -1 : 0;
}
