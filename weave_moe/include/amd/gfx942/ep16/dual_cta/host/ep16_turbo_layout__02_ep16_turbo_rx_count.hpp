static inline uint32_t ep16_turbo_rx_count(const Ep16TurboShape& s) {
#ifdef WEAVE_V41_DEDUP
  if (s.mode == 2u) {
    const uint32_t nch = ep16t_v41_nchunks(s);
    return 1u + 2u * nch; // 1 partner meta + nch partner disp + nch partner ret
  }
#endif
  const uint32_t cap = s.capacity;
  const uint32_t K = ep16t_slot_chunk(s);
  const uint32_t nch = ep16t_nchunk(s);
  uint32_t n = 8u + ((K > 1u) ? 8u * nch : 8u * cap);   // metadata + dispatch payload
  if (s.mode == 2u) n += (K > 1u) ? ep16t_nnodechunk(s) : s.node_tokens;
  else n += 8u * cap;                                  // per-slot RETURN
  return n;
}

// ---------------------------------------------------------------------------
// arena layout
// ---------------------------------------------------------------------------
static inline int ep16_turbo_plan_arena(const Ep16TurboShape& s, Ep16ArenaLayout* out) {
  const char* why = nullptr;
  int rc = ep16_turbo_validate_shape(s, &why);
  if (rc) return rc;

  const uint64_t cap = s.capacity;
  const uint64_t MR = (uint64_t)V809_META_HEADER + cap * (uint64_t)V809_META_STRIDE;
  const uint64_t PB = s.hidden;                      // FP8 row
  const uint64_t SGB = (uint64_t)ep16t_scale_groups(s) * 4ull;
  const uint64_t HB = (uint64_t)s.hidden * 2ull;     // BF16 row
  const uint64_t NT = s.node_tokens;
  const bool m2 = (s.mode == 2u);
  const uint64_t D = EP16T_DUMMY_BYTES;

  uint64_t sz[EP16_AR_COUNT];
  uint32_t zr[EP16_AR_COUNT];
  for (int i = 0; i < EP16_AR_COUNT; ++i) { sz[i] = D; zr[i] = 0u; }

  // mn_gda_mesh indexes tx_flags with the ABSOLUTE peer rank (0..15), four
  // channels, kWindow cells of 8 bytes each.
  sz[EP16_AR_TX_FLAGS] = (uint64_t)MN_GDA_MAX_RANKS * EP16T_CHANNELS * MN_GDA_MESH_WINDOW * 8ull;
  sz[EP16_AR_RECV_META] = 16ull * MR;
  sz[EP16_AR_RECV_PAYLOAD] = 16ull * cap * PB;
  sz[EP16_AR_RECV_SCALE] = 16ull * cap * SGB;
  sz[EP16_AR_RECV_PROGRESS] = 16ull * sizeof(V809SourceProgress);
  // D1: the readiness words are followed by one u64 group bitmap per 64
  // consecutive slots and source, i.e. world * ceil(cap/64) words.
  sz[EP16_AR_RECV_PAYLOAD_READY] = 16ull * cap * 4ull +
      (uint64_t)s.world * ep16t_div_up(cap, 64ull) * 8ull;
  sz[EP16_AR_RETURN_RECV_PAYLOAD] = 16ull * cap * HB;
  sz[EP16_AR_RETURN_READY] = 16ull * cap * 4ull;
  sz[EP16_AR_NODE_PARTIAL] = m2 ? (8ull * NT * (uint64_t)s.hidden * 4ull) : D;
  sz[EP16_AR_NODE_ARRIVAL] = m2 ? (NT * 4ull) : D;
  sz[EP16_AR_NODE_OUTPUT] = m2 ? (NT * HB) : D;
  sz[EP16_AR_NODE_RECV] = m2 ? (NT * HB) : D;
  sz[EP16_AR_NIC_META_FLAG] = 16ull * 8ull;
  sz[EP16_AR_NIC_PAYLOAD_FLAG] = 16ull * cap * 8ull;
  sz[EP16_AR_NIC_RETURN_FLAG] = m2 ? D : (16ull * cap * 8ull);
  sz[EP16_AR_NIC_NODE_FLAG] = m2 ? (NT * 8ull) : D;
  sz[EP16_AR_TX_META_STAGE] = 8ull * MR;
  sz[EP16_AR_TX_PAYLOAD_STAGE] = 8ull * cap * PB;
  sz[EP16_AR_TX_SCALE_STAGE] = 8ull * cap * SGB;
  sz[EP16_AR_TX_PROGRESS_STAGE] = 8ull * sizeof(V809SourceProgress);
  sz[EP16_AR_TX_PAYLOAD_READY_STAGE] = 8ull * cap * 4ull;
  sz[EP16_AR_TX_RETURN_STAGE] = m2 ? D : (8ull * cap * HB);
  sz[EP16_AR_TX_HOME_ARRIVAL_STAGE] = 8ull * cap * 4ull;

  // Readiness/cursor/flag words must start every generation at zero.  Bulk
  // data regions are fully written before any consumer reads them.
  zr[EP16_AR_RECV_PROGRESS] = 1u;
  zr[EP16_AR_RECV_PAYLOAD_READY] = 1u;
  zr[EP16_AR_RETURN_READY] = 1u;
  zr[EP16_AR_NODE_ARRIVAL] = m2 ? 1u : 0u;
  zr[EP16_AR_NIC_META_FLAG] = 1u;
  zr[EP16_AR_NIC_PAYLOAD_FLAG] = 1u;
  zr[EP16_AR_NIC_RETURN_FLAG] = m2 ? 0u : 1u;
  zr[EP16_AR_NIC_NODE_FLAG] = m2 ? 1u : 0u;
  zr[EP16_AR_TX_PROGRESS_STAGE] = 1u;
  zr[EP16_AR_TX_PAYLOAD_READY_STAGE] = 1u;
  zr[EP16_AR_TX_HOME_ARRIVAL_STAGE] = 1u;

  uint64_t cursor = 0;
  for (int i = 0; i < EP16_AR_COUNT; ++i) {
    out->off[i] = cursor;
    out->size[i] = sz[i];
    out->zero_on_reset[i] = zr[i];
    cursor = ep16t_align_up(cursor + sz[i], EP16T_ARENA_ALIGN);
  }
  out->total_bytes = cursor;
  out->meta_region_bytes = MR;
  out->payload_row_bytes = PB;
  out->scale_row_bytes = SGB;
  out->hidden_row_bytes = HB;
  return 0;
}

// ---------------------------------------------------------------------------
// scratch layout
// ---------------------------------------------------------------------------
static inline int ep16_turbo_plan_scratch(const Ep16TurboShape& s, Ep16ScratchLayout* out) {
  const char* why = nullptr;
  int rc = ep16_turbo_validate_shape(s, &why);
  if (rc) return rc;

  const uint64_t cap = s.capacity;
  const uint64_t MR = (uint64_t)V809_META_HEADER + cap * (uint64_t)V809_META_STRIDE;
  const uint64_t LE = ep16t_local_experts(s);
  const uint64_t RR = s.route_rows;
  const uint64_t T = s.t_local;
  const uint64_t NT = s.node_tokens;
  const uint64_t HB = (uint64_t)s.hidden * 2ull;
  const uint64_t D = EP16T_DUMMY_BYTES;
  const bool m2 = (s.mode == 2u);

  uint32_t txc[32];
  ep16_turbo_tx_counts(s, txc);
  uint32_t tx_total = 0;
  for (int q = 0; q < 32; ++q) { out->tx_offset[q] = tx_total; out->tx_count[q] = txc[q]; tx_total += txc[q]; }
  const uint32_t rx_total = ep16_turbo_rx_count(s);
  out->tx_total = tx_total;
  out->rx_total = rx_total;

  uint64_t sz[EP16_SC_COUNT];
  uint32_t zr[EP16_SC_COUNT];
  for (int i = 0; i < EP16_SC_COUNT; ++i) { sz[i] = D; zr[i] = 0u; }

  sz[EP16_SC_LOCAL_META] = 16ull * MR;
  sz[EP16_SC_PEER_TABLES] = EP16_PT_BYTES;
  sz[EP16_SC_BUCKET_COUNT] = 16ull * 4ull;            zr[EP16_SC_BUCKET_COUNT] = 1u;
  sz[EP16_SC_BUCKET_CURSOR] = 16ull * 4ull;           zr[EP16_SC_BUCKET_CURSOR] = 1u;
  sz[EP16_SC_BUCKET_PREFIX] = 17ull * 4ull;           zr[EP16_SC_BUCKET_PREFIX] = 1u;
  sz[EP16_SC_CHUNK_PREFIX] = 17ull * 4ull;            zr[EP16_SC_CHUNK_PREFIX] = 1u;
  sz[EP16_SC_TOTAL_CHUNKS] = D;                       zr[EP16_SC_TOTAL_CHUNKS] = 1u;
  sz[EP16_SC_ERROR] = D;                              zr[EP16_SC_ERROR] = 1u;
  sz[EP16_SC_SYNC_STATE] = D;                         zr[EP16_SC_SYNC_STATE] = 1u;
  sz[EP16_SC_EXPERT_COUNTS] = LE * 4ull;              zr[EP16_SC_EXPERT_COUNTS] = 1u;
  sz[EP16_SC_EXPERT_OFFSETS] = (LE + 1ull) * 4ull;    zr[EP16_SC_EXPERT_OFFSETS] = 1u;
  sz[EP16_SC_EXPERT_CURSORS] = LE * 4ull;             zr[EP16_SC_EXPERT_CURSORS] = 1u;
  sz[EP16_SC_SORTED_IDS] = (RR + 64ull) * 4ull;
  sz[EP16_SC_SORTED_WEIGHTS] = (RR + 64ull) * 4ull;
  sz[EP16_SC_SORTED_EXPERT_IDS] = ep16t_div_up(RR + 64ull, 32ull) * 4ull;
  sz[EP16_SC_NUM_VALID_IDS] = D;                      zr[EP16_SC_NUM_VALID_IDS] = 1u;
  sz[EP16_SC_SORT_STATS] = D;                         zr[EP16_SC_SORT_STATS] = 1u;
  sz[EP16_SC_SOURCE_BUCKET_ROWS] = 16ull * 4ull;      zr[EP16_SC_SOURCE_BUCKET_ROWS] = 1u;
  sz[EP16_SC_CK_A] = ((64ull + 16ull * (RR / 16ull) + 255ull) & ~255ull) + 2ull * 1024ull * 4ull + 4096ull;
#ifdef V44_CKA_SHADOW
  // v44 G2: s1 sorted ids (kernel ABI union alias of ck_a_scale, MUST stay intact)
  //   + cached row-sorted A shadow = A rows + A scales + identity ids (r88 layout)
  sz[EP16_SC_CK_A_SCALE] = ep16t_align_up((RR + 64ull) * 4ull, 4096ull) +
                           ep16t_align_up(RR * (uint64_t)s.hidden, 4096ull) +
                           ep16t_align_up(RR * (uint64_t)(s.hidden / 128u) * 4ull, 4096ull) + (RR + 64ull) * 4ull;
#elif defined(WEAVE_V41_DEDUP)
  // DUAL_CTA private MTYPE=RW cached scratch shadow for pulled RECV_PAYLOAD + RECV_SCALE (+16 zeroed pad rows)
  // Keeps IPC/RDMA arena 100% uncached (zero PCIe/MALL hazard) while GEMM1 hits L1 + 4 MB XCD L2 + 128 MB MALL L3!
  sz[EP16_SC_CK_A_SCALE] = ep16t_align_up((RR + 64ull) * 4ull, 4096ull) +
                           ep16t_align_up((16ull * cap + 16ull) * (uint64_t)s.hidden, 4096ull) +
                           ep16t_align_up((16ull * cap + 16ull) * (uint64_t)(s.hidden / 128u) * 4ull, 4096ull);
#else
  sz[EP16_SC_CK_A_SCALE] = (RR + 64ull) * 4ull;
#endif
  sz[EP16_SC_CK_QUANT_OUTPUT] = (RR + 16ull) * (uint64_t)s.intermediate;
  sz[EP16_SC_CK_QUANT_SCALE] = (RR + 16ull) * (uint64_t)(s.intermediate / 128u) * 4ull;
  sz[EP16_SC_CK_M64_SORTED_IDS] = (RR + 64ull) * 4ull;
  sz[EP16_SC_CK_M64_EXPERT_IDS] = ep16t_div_up(RR + 64ull, 64ull) * 4ull;
  sz[EP16_SC_CK_M64_OFFSETS] = (LE + 1ull) * 4ull;    zr[EP16_SC_CK_M64_OFFSETS] = 1u;
  sz[EP16_SC_CK_M64_CURSORS] = (LE + 1ull) * 4ull;    zr[EP16_SC_CK_M64_CURSORS] = 1u;
  sz[EP16_SC_CK_MAX_TOKEN_ID] = (LE + 2ull) * 4ull;   zr[EP16_SC_CK_MAX_TOKEN_ID] = 1u;
  sz[EP16_SC_CK_DIAGNOSTICS] = D;                     zr[EP16_SC_CK_DIAGNOSTICS] = 1u;
#ifdef WEAVE_V41_DEDUP
  sz[EP16_SC_PLAN_FLAGS] = 4096ull;                   zr[EP16_SC_PLAN_FLAGS] = 1u;
#else
  sz[EP16_SC_PLAN_FLAGS] = D;                         zr[EP16_SC_PLAN_FLAGS] = 1u;
#endif
  sz[EP16_SC_A_TILE_READY] = (RR / 16ull + 64ull) * 4ull;     zr[EP16_SC_A_TILE_READY] = 1u;
  sz[EP16_SC_A_TILE_ROWS_DONE] = (RR / 16ull + 64ull) * 4ull; zr[EP16_SC_A_TILE_ROWS_DONE] = 1u;
  sz[EP16_SC_STAGE1_TILE_DONE] = (RR / 16ull + 64ull) * 4ull; zr[EP16_SC_STAGE1_TILE_DONE] = 1u;
  sz[EP16_SC_ROW_N_DONE] = (RR / 16ull + 64ull) * 4ull;       zr[EP16_SC_ROW_N_DONE] = 1u;
  sz[EP16_SC_BUCKET_DONE] = 16ull * cap * 4ull;       zr[EP16_SC_BUCKET_DONE] = 1u;
  sz[EP16_SC_BUCKET_ROUTE_ROWS] = 16ull * cap * (uint64_t)s.topk * 4ull;
  sz[EP16_SC_BUCKET_SENT] = 16ull * cap * 4ull;       zr[EP16_SC_BUCKET_SENT] = 1u;
  sz[EP16_SC_ROW_ROUTE_ID] = (RR + 64ull) * 4ull;
  sz[EP16_SC_STAGE2_WEIGHTS] = (RR + 64ull) * 4ull;
  sz[EP16_SC_GEMM2_OUTPUT] = (RR + 16ull) * HB;
  sz[EP16_SC_TRACE] = 4096ull * 8ull;                 zr[EP16_SC_TRACE] = 1u;
  sz[EP16_SC_BYTE_COUNTERS] = D;                      zr[EP16_SC_BYTE_COUNTERS] = 1u;
  sz[EP16_SC_SCATTER_TIME] = s.enable_scatter_time ? (16ull * cap * 8ull) : D;
  sz[EP16_SC_DISPATCH_TIME] = s.enable_dispatch_time ? (16ull * cap * 8ull) : D;
  // D6: [0,T) completion words + [T,2T) per-token column-slice bitmasks.
  sz[EP16_SC_HOME_DONE] = 2ull * T * 4ull;            zr[EP16_SC_HOME_DONE] = 1u;
#ifdef WEAVE_V41_DEDUP
  sz[EP16_SC_HOME_SLOTS] = (NT > T ? NT : T) * 16ull * 4ull;
#else
  sz[EP16_SC_HOME_SLOTS] = T * 16ull * 4ull;
#endif
  sz[EP16_SC_HOME_EXPECTED] = T * 4ull;               zr[EP16_SC_HOME_EXPECTED] = 1u;
  sz[EP16_SC_HOME_ARRIVAL] = T * 4ull;                zr[EP16_SC_HOME_ARRIVAL] = 1u;
  sz[EP16_SC_POST_CONTROL] = (uint64_t)V1988_POST_HEADER_BYTES + 4096ull;
  zr[EP16_SC_POST_CONTROL] = 1u;
  sz[EP16_SC_PEER_POST_STATE] = 2ull * 16ull * 8ull;  zr[EP16_SC_PEER_POST_STATE] = 1u;
  sz[EP16_SC_NODE_EXPECTED] = m2 ? (NT * 4ull) : D;   // host-filled, never auto-zeroed
  sz[EP16_SC_NODE_RANK_MASK] = m2 ? (NT * 4ull) : D;  // host-filled
  // D6: [0,NT) completion words + [NT,2NT) per-token column-slice bitmasks.
  sz[EP16_SC_NODE_READY] = m2 ? (NT * 8ull) : D;      zr[EP16_SC_NODE_READY] = m2 ? 1u : 0u;
  sz[EP16_SC_NODE_RECV_READY] = m2 ? (NT * 4ull) : D; zr[EP16_SC_NODE_RECV_READY] = m2 ? 1u : 0u;
  sz[EP16_SC_NODE_SEND_EXPECT] = m2 ? (NT * 4ull) : D;  // host-filled
  sz[EP16_SC_ONES_WORD] = D;                          // host-filled with 1
  sz[EP16_SC_COMPUTE_DONE] = D;                       zr[EP16_SC_COMPUTE_DONE] = 1u;
  sz[EP16_SC_GDA_STATE] = 32ull * 4ull * 8ull;        zr[EP16_SC_GDA_STATE] = 1u;
  sz[EP16_SC_TX_JOBS] = (uint64_t)tx_total * sizeof(Ep16TxJob);
  sz[EP16_SC_RX_JOBS] = (uint64_t)rx_total * sizeof(Ep16RxJob);
  sz[EP16_SC_ENVELOPE] = sizeof(V983Envelope);
  sz[EP16_SC_CONTEXT] = sizeof(Ep16TurboContext);

  uint64_t cursor = 0;
  for (int i = 0; i < EP16_SC_COUNT; ++i) {
    out->off[i] = cursor;
    out->size[i] = sz[i];
    out->zero_on_reset[i] = zr[i];
    cursor = ep16t_align_up(cursor + sz[i], EP16T_SCRATCH_ALIGN);
  }
  out->total_bytes = cursor;
  return 0;
}

// ---------------------------------------------------------------------------
// address helpers
// ---------------------------------------------------------------------------
struct Ep16TurboBases {
  uint64_t arena;                 // my own arena VA
  uint64_t scratch;               // my own scratch VA
  uint64_t arena_va[16];          // address I use to reach rank d's arena
};

static inline uint64_t ep16t_a(const Ep16TurboBases& b, const Ep16ArenaLayout& L, int r) {
  return b.arena + L.off[r];
}
static inline uint64_t ep16t_s(const Ep16TurboBases& b, const Ep16ScratchLayout& L, int r) {
  return b.scratch + L.off[r];
}
static inline uint64_t ep16t_peer_a(const Ep16TurboBases& b, const Ep16ArenaLayout& L,
                                    uint32_t d, int r) {
  return b.arena_va[d] + L.off[r];
}

// ---------------------------------------------------------------------------
// Peer tables.  Writes EP16_PT_BYTES into `blob`, ready for one H2D copy into
// EP16_SC_PEER_TABLES.
//
//   d on my node  -> arena_va[d] + region offset + my-rank slice
//   d remote      -> LOCAL TX staging slice for peer index (d & 7)
// ---------------------------------------------------------------------------
static inline int ep16_turbo_build_peer_tables(const Ep16TurboShape& s,
                                               const Ep16ArenaLayout& L,
                                               const Ep16TurboBases& b,
                                               uint64_t* blob /* EP16_PT_BYTES/8 u64 */) {
  const uint64_t cap = s.capacity;
  const uint64_t MR = L.meta_region_bytes;
  const uint64_t PB = L.payload_row_bytes;
  const uint64_t SGB = L.scale_row_bytes;
  const uint64_t HB = L.hidden_row_bytes;
  const uint64_t PROG = sizeof(V809SourceProgress);
  const uint32_t m = s.rank;
  const uint32_t my_node = m >> 3u;

  uint64_t* peer_meta = blob + EP16_PT_PEER_META / 8;
  uint64_t* peer_payload = blob + EP16_PT_PEER_PAYLOAD / 8;
  uint64_t* peer_scale = blob + EP16_PT_PEER_SCALE / 8;
  uint64_t* peer_progress = blob + EP16_PT_PEER_PROGRESS / 8;
  uint64_t* peer_ready = blob + EP16_PT_PEER_PAYLOAD_READY / 8;
  uint64_t* peer_return = blob + EP16_PT_PEER_RETURN_PAYLOAD / 8;
  uint64_t* peer_home = blob + EP16_PT_PEER_HOME_ARRIVAL / 8;
  uint64_t* node_partial_tbl = blob + EP16_PT_NODE_PARTIAL / 8;
  uint64_t* node_arrival_tbl = blob + EP16_PT_NODE_ARRIVAL / 8;

  // local_meta[] is rank-local staging and needs the scratch layout; it is
  // filled by ep16_turbo_fill_local_meta_table() into the same blob.
#ifdef WEAVE_V41_DEDUP
  if (s.mode == 2u) {
    const uint32_t node_base = my_node * 8u;
    for (uint32_t src = 0; src < 16u; ++src) {
      const uint32_t h = node_base + (src & 7u);
      if (!b.arena_va[h]) return 100 + (int)h;
      peer_meta[src] = ep16t_peer_a(b, L, h, EP16_AR_RECV_META) + (uint64_t)src * MR;
      peer_payload[src] = ep16t_peer_a(b, L, h, EP16_AR_RECV_PAYLOAD) + (uint64_t)src * cap * PB;
      peer_scale[src] = ep16t_peer_a(b, L, h, EP16_AR_RECV_SCALE) + (uint64_t)src * cap * SGB;
      peer_progress[src] = ep16t_peer_a(b, L, h, EP16_AR_RECV_PROGRESS) + (uint64_t)src * PROG;
      peer_ready[src] = ep16t_peer_a(b, L, h, EP16_AR_RECV_PAYLOAD_READY) + (uint64_t)src * cap * 4ull;
      const bool same_node = ((src >> 3u) == my_node);
      if (same_node) {
        peer_return[src] = ep16t_peer_a(b, L, src, EP16_AR_RETURN_RECV_PAYLOAD) + (uint64_t)m * cap * HB;
        peer_home[src] = ep16t_peer_a(b, L, src, EP16_AR_RETURN_READY) + (uint64_t)m * cap * 4ull;
      } else {
        peer_return[src] = ep16t_a(b, L, EP16_AR_TX_RETURN_STAGE);
        peer_home[src] = ep16t_a(b, L, EP16_AR_TX_HOME_ARRIVAL_STAGE) + (uint64_t)(src & 7u) * cap * 4ull;
      }
    }
    for (uint32_t j = 0; j < 8u; ++j) {
      const uint32_t d = node_base + j;
      node_partial_tbl[j] = ep16t_peer_a(b, L, d, EP16_AR_NODE_PARTIAL);
      node_arrival_tbl[j] = ep16t_peer_a(b, L, d, EP16_AR_NODE_ARRIVAL);
    }
    return 0;
  }
#endif
  for (uint32_t d = 0; d < 16u; ++d) {
    const bool same_node = ((d >> 3u) == my_node);
    const uint32_t p = d & 7u;
    if (same_node) {
      if (!b.arena_va[d]) return 100 + (int)d;      // missing IPC mapping
      peer_meta[d] = ep16t_peer_a(b, L, d, EP16_AR_RECV_META) + (uint64_t)m * MR;
      peer_payload[d] = ep16t_peer_a(b, L, d, EP16_AR_RECV_PAYLOAD) + (uint64_t)m * cap * PB;
      peer_scale[d] = ep16t_peer_a(b, L, d, EP16_AR_RECV_SCALE) + (uint64_t)m * cap * SGB;
      peer_progress[d] = ep16t_peer_a(b, L, d, EP16_AR_RECV_PROGRESS) + (uint64_t)m * PROG;
      peer_ready[d] = ep16t_peer_a(b, L, d, EP16_AR_RECV_PAYLOAD_READY) + (uint64_t)m * cap * 4ull;
      peer_return[d] = ep16t_peer_a(b, L, d, EP16_AR_RETURN_RECV_PAYLOAD) + (uint64_t)m * cap * HB;
      peer_home[d] = ep16t_peer_a(b, L, d, EP16_AR_RETURN_READY) + (uint64_t)m * cap * 4ull;
    } else {
      peer_meta[d] = ep16t_a(b, L, EP16_AR_TX_META_STAGE) + (uint64_t)p * MR;
      peer_payload[d] = ep16t_a(b, L, EP16_AR_TX_PAYLOAD_STAGE) + (uint64_t)p * cap * PB;
      peer_scale[d] = ep16t_a(b, L, EP16_AR_TX_SCALE_STAGE) + (uint64_t)p * cap * SGB;
      peer_progress[d] = ep16t_a(b, L, EP16_AR_TX_PROGRESS_STAGE) + (uint64_t)p * PROG;
      peer_ready[d] = ep16t_a(b, L, EP16_AR_TX_PAYLOAD_READY_STAGE) + (uint64_t)p * cap * 4ull;
      peer_return[d] = (s.mode == 2u)
          ? ep16t_a(b, L, EP16_AR_TX_RETURN_STAGE)
          : (ep16t_a(b, L, EP16_AR_TX_RETURN_STAGE) + (uint64_t)p * cap * HB);
      peer_home[d] = ep16t_a(b, L, EP16_AR_TX_HOME_ARRIVAL_STAGE) + (uint64_t)p * cap * 4ull;
    }
  }
  const uint32_t node_base = my_node * 8u;
  for (uint32_t j = 0; j < 8u; ++j) {
    const uint32_t d = node_base + j;
    node_partial_tbl[j] = (s.mode == 2u) ? ep16t_peer_a(b, L, d, EP16_AR_NODE_PARTIAL) : 0ull;
    node_arrival_tbl[j] = (s.mode == 2u) ? ep16t_peer_a(b, L, d, EP16_AR_NODE_ARRIVAL) : 0ull;
  }
  return 0;
}

// local_meta_table is filled separately because it needs the scratch layout.
static inline void ep16_turbo_fill_local_meta_table(const Ep16ArenaLayout& L,
                                                    const Ep16ScratchLayout& S,
                                                    const Ep16TurboBases& b,
                                                    uint64_t* blob) {
  uint64_t* local_meta = blob + EP16_PT_LOCAL_META / 8;
  const uint64_t base = b.scratch + S.off[EP16_SC_LOCAL_META];
  for (uint32_t d = 0; d < 16u; ++d) local_meta[d] = base + (uint64_t)d * L.meta_region_bytes;
}
