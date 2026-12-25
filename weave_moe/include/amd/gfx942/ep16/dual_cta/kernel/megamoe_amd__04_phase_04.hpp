  const bool dual = (e.t_local >= 16u);
  const unsigned n_comp_groups = dual ? 148u : 80u;
  const unsigned NT = x.node_tokens;
  const unsigned M = v41_num_mb(NT);
  auto* pf = reinterpret_cast<unsigned*>(o.plan_flags);
#if V46_SP
  (void)pf; (void)M; (void)n_comp_groups; (void)dual;
#if DUAL_CTA_PATHB
  v46_main_pathb(env, o, x, arena, cta, wave FI_CTX_ARG);
#else
  v46_main(env, o, x, arena, cta, wave FI_CTX_ARG);
#endif
  FI_CLOSE();
  return;
#else

  // ---------------- ROLE 1: Inter-Node RDMA Engine (CTAs 0..3, w4 = 4 QPs on owner_peer) ----------------
  if (cta < 4u && wave == 4u) {
    ep16_gda_wave4(env, o, x FI_CTX_ARG);
    __syncwarp();
    FI_CLOSE();
    return;
  }

  // ---------------- ROLE 2A: Meta Stage + 33-job Inter-Node RX Watcher + Home (CTAs 0..3, w5) ----------------
  if (cta < 4u && wave == 5u) {
    FI_BG(V1988_FI_CORE, 15u, cta);  // WP probe 15: local meta + payload stage (FI0: no-op)
#if !V45_META
    v41_stage_local_meta(env, o, x);
#endif
    FI_EG(V1988_FI_CORE, 15u, cta);
    // V42 D1: a PURE RX watcher (no O(t_local) HomeCombine scan in the same loop!)
    FI_BG(V1988_FI_CORE, 45u, cta);  // WP probe 45: inter-node RX flag watch window (FI0: no-op)
    v41_combine_loop(env, o, x, cta, 4u, true, false, false, false FI_CTX_ARG);
    FI_EG(V1988_FI_CORE, 45u, cta);
#if V44_COMBINE
    V45_COMBINE_LOOP(env, o, x, cta, true, true, true FI_CTX_ARG);  // / v45 M1
#else
    v41_combine_loop(env, o, x, cta, 4u, false, true, true, true FI_CTX_ARG);
#endif
    if ((tid & 63u) == 0u && trace) trace[16u + cta * 16u + 5u] = v983_clock();
    FI_CLOSE();
    return;
  }

  // ---------------- ROLE 2C: Continuous Return Overlap Engine (CTAs 0..3, w6..w7 = 8 waves) ----------------
  if (cta < 4u && wave >= 6u) {
    const unsigned r_worker = cta * 2u + (wave - 6u);
#if V44_COMBINE
    V45_COMBINE_LOOP(env, o, x, 4u + r_worker, true, true, true FI_CTX_ARG);  // / v45 M1
#else
    v41_combine_loop(env, o, x, r_worker, 8u, false, true, true, true FI_CTX_ARG);
#endif
    if ((tid & 63u) == 0u && trace) trace[16u + cta * 16u + 5u] = v983_clock();
    FI_CLOSE();
    return;
  }

  // ---------------- ROLE 2B: Local Payload Stage + Intra-Node xGMI Pull -> Return/Combine (CTAs 4..11, w4..w7) ----------------
  if (cta >= 4u && cta < 12u && wave >= 4u) {
    const unsigned p_worker = (cta - 4u) * 4u + (wave - 4u); // 0..31
#if V45_META || V45_STAGE
    v45_front_stage(env, o, x, p_worker, 32u + n_comp_groups * 4u FI_CTX_ARG);  // F1/F2
#endif
#if !V45_STAGE
    v41_stage_local_payload(env, o, x, p_worker);
#endif
    if (p_worker == 0u && (tid & 63u) == 0u && trace) trace[16u + cta * 16u + 2u] = v983_clock();
    // V42 D5: wait for microbatch b's readiness flags, then join the 624-worker copy
    for (unsigned b = 0u; b < M; ++b) {
#if V45_PULL != 2
      v42_pull_wait_mb(env, o, x, b, p_worker);
#endif
      // V42G G3: compute waves only join MB0's copy; MB1.. are copied by these 32 waves
      V45_PULL_COPY(env, o, x, b, p_worker, (b == 0u) ? (32u + n_comp_groups * 4u) : 32u FI_CTX_ARG);  // v45 F3
    }
    // Immediately help Return/Combine for MB 0..M-1!
#if V44_COMBINE
    V45_COMBINE_LOOP(env, o, x, 12u + p_worker, true, true, true FI_CTX_ARG);  // / v45 M1
#else
    v41_combine_loop(env, o, x, p_worker, 32u, false, true, true, true FI_CTX_ARG);
#endif
    if ((tid & 63u) == 0u && trace) trace[16u + cta * 16u + 5u] = v983_clock();
    FI_CLOSE();
    return;
  }

  // ---------------- ROLE 3: 148 Compute Groups (592 waves!) -> M-Microbatch Pipelined Compute ----------------
  if (wave >= 4u && !dual) {
    FI_CLOSE();
    return;
  }
  const unsigned grp_id = (wave < 4u) ? cta : (80u + (cta - 12u)); // 0..147 (when dual), 0..79 (when !dual)
  const unsigned ltid = tid & 255u;

#if V45_META || V45_STAGE
  v45_front_stage(env, o, x, 32u + grp_id * 4u + (wave & 3u), 32u + n_comp_groups * 4u FI_CTX_ARG);  // F1/F2
#endif
  if (!v41_meta_wait_and_scan(env, o, x, arena, grp_id, n_comp_groups)) {
    FI_CLOSE();
    return;
  }

  // V42 D5: the 592 compute waves are idle here -> they join the cooperative
  // intra-node xGMI pull of EVERY microbatch (624 workers instead of 32).
  {
    const unsigned pw = 32u + grp_id * 4u + (wave & 3u);
    const unsigned nw = 32u + n_comp_groups * 4u;
    V45_PULL_COPY(env, o, x, 0u, pw, nw FI_CTX_ARG); // V42G G3: MB0 only / v45 F3
  }
  weave_4wave_barrier_65440(arena);
  if (__builtin_amdgcn_readfirstlane(ep16_load_relaxed((unsigned*)e.error))) { FI_CLOSE(); return; }

  const auto start_c = __builtin_amdgcn_s_memrealtime();
  for (unsigned b = 0u; b < M; ++b) {
    unsigned g2_base = 0u;
    if (!v41_mb_route_plan(env, o, x, arena, grp_id, n_comp_groups, b, M, g2_base)) {
      FI_CLOSE();
      return;
    }
    // Wait ONLY for MB b xGMI Pull (MB 1..M-1 are ALREADY pulled in background -> ZERO wait!)
    if (ltid == 0u) {
      unsigned sp = 0u;
      while (v42_ld_agent_rlx(pf + 16u + b) == 0u) {
        if ((sp & 63u) == 0u && (ep16_load_relaxed((unsigned*)e.error) || (__builtin_amdgcn_s_memrealtime() - start_c > x.timeout_ticks))) {
          v983_error((unsigned*)e.error, 916u);
          break;
        }
        if (sp < 64u) asm volatile("s_nop 0\n" ::: "memory");
        else __builtin_amdgcn_s_sleep(1);
        ++sp;
      } v42_acq_agent();
      if (grp_id == 0u && trace) trace[1308u + b] = v983_clock(); // t_g1_start[b]
    }
    weave_4wave_barrier_65440(arena);
    if (__builtin_amdgcn_readfirstlane(ep16_load_relaxed((unsigned*)e.error))) { FI_CLOSE(); return; }

#if V44_CKA
    if (!v44_cka_gather(env, o, x, arena, grp_id, n_comp_groups, b)) { FI_CLOSE(); return; }
#endif
    // GEMM1(MB b): BK=128 double-buffered + IN-PLACE W1 prefetch + cached A + ZERO wait!
    weave_v4_gemm1_direct(env, o, arena, false, trace + 1340u + b, true FI_CTX_ARG);
    if (ltid == 0u && grp_id == 0u && trace) trace[1312u + b] = v983_clock(); // t_g1_end[b]
    if (__builtin_amdgcn_readfirstlane(ep16_load_relaxed((unsigned*)e.error))) { FI_CLOSE(); return; }

    // Ping-pong safety check before GEMM2(MB b) writes gemm2_output + g2_base
    if (b >= 1u) {
      const unsigned half_rr = env.ck.ck_route_rows >> 1u;
      const bool pingpong = (M >= 2u && g2_base == ((b & 1u) * half_rr) && half_rr > 0u); // V42 D4
      const bool need_wait = pingpong ? (b >= 2u) : true;
      const unsigned prev_b = pingpong ? (b - 2u) : (b - 1u);
      if (need_wait && ltid == 0u) {
        while (v42_ld_agent_rlx(pf + 96u + prev_b) == 0u) {
          if (ep16_load_relaxed((unsigned*)e.error) || (__builtin_amdgcn_s_memrealtime() - start_c > x.timeout_ticks)) {
            v983_error((unsigned*)e.error, 917u);
            break;
          }
          __builtin_amdgcn_s_sleep(1);
        } v42_acq_agent();
      }
      weave_4wave_barrier_65440(arena);
      if (__builtin_amdgcn_readfirstlane(ep16_load_relaxed((unsigned*)e.error))) { FI_CLOSE(); return; }
    }

    // GEMM2(MB b) -> immediately triggers Return Overlap waves via bucket_done!
    weave_v4_gemm2_direct(env, o, arena, false, (unsigned*)x.compute_done, trace + 1350u + b, g2_base FI_CTX_ARG);
    if (ltid == 0u && grp_id == 0u && trace) trace[1316u + b] = v983_clock(); // t_g2_end[b]

    // Grid barrier across n_comp_groups before starting MB b+1 RoutePlan
    if (ltid == 0u) {
      __threadfence();
      const unsigned done = __hip_atomic_fetch_add(pf + 64u + b, 1u, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + 1u;
      if (done == n_comp_groups) {
        if (b + 1u == M && trace) {
          trace[16u + cta * 16u + 9u] = trace[1312u + b];
          trace[16u + cta * 16u + 10u] = v983_clock();
        }
        v41_st_agent_u32(pf + 48u + b, 1u);
      }
      while (v42_ld_agent_rlx(pf + 48u + b) == 0u) {
        if (ep16_load_relaxed((unsigned*)e.error)) break;
        asm volatile("s_nop 0\n" ::: "memory");
      } v42_acq_agent();
    }
    weave_4wave_barrier_65440(arena);
    if (__builtin_amdgcn_readfirstlane(ep16_load_relaxed((unsigned*)e.error))) { FI_CLOSE(); return; }
  }

  if (ltid == 0u && trace) {
    trace[16u + cta * 16u + 9u] = trace[1312u + M - 1u];
    trace[16u + cta * 16u + 10u] = v983_clock();
  }

  // Reclaim ALL 592 Compute waves into final Return/NodeReduce/HomeCombine drain (632 waves total!)
  const unsigned tail_worker = grp_id * 4u + (wave & 3u);
#if V44_COMBINE
  V45_COMBINE_LOOP(env, o, x, 44u + tail_worker, true, true, true FI_CTX_ARG);  // / v45 M1: all 592 waves
#else
  v41_combine_loop(env, o, x, tail_worker, n_comp_groups * 4u, false, true, true, true FI_CTX_ARG);
#endif
  if (ltid == 0u && trace) trace[16u + cta * 16u + 11u] = v983_clock();
  FI_CLOSE();
#endif  // V46_SP
}
