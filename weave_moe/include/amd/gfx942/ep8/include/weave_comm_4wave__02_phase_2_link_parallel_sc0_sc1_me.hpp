    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
    __syncwarp();

    if (lane == 0u) {
      const unsigned done = __hip_atomic_fetch_add(
          flags + 3u, active, __ATOMIC_ACQ_REL, __HIP_MEMORY_SCOPE_AGENT) + active;
      if (done == e.t_local) {
        unsigned prefix = 0u;
        for (unsigned d = 0u; d < e.world; ++d) {
          const unsigned n = count[d];
          reinterpret_cast<uint64_t*>(local_meta[d])[0] = n;
          reinterpret_cast<uint64_t*>(local_meta[d])[1] = e.capacity;
          reinterpret_cast<unsigned*>(e.bucket_prefix)[d] = prefix;
          prefix += n;
        }
        reinterpret_cast<unsigned*>(e.bucket_prefix)[e.world] = prefix;
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "agent");
        weave_comm_st_agent_release(flags + 0u, 1u);
      }
    }
    __syncwarp();
  }

  if (lane == 0u && trace) {
    trace[16u + cta * 16u + 1u] = weave_comm_clock();
  }
  FI_EG(V1988_FI_PHASE, V1988_EV_LOCAL_PLAN, e.t_local);
}

// ---------------------------------------------------------------------------
// Phase 2: Link-parallel SC0|SC1 metadata & payload dispatch.
// ---------------------------------------------------------------------------
__device__ __forceinline__ void v983_dispatch_4wave(
    const WeaveDispatchExt& env,
    const V983Ov1Ext& o,
    const V1864Roles& roles FI_CTX_PARAM) {
  const V964DispatchExt& e = env.base;
  const unsigned cta = blockIdx.x;
  const unsigned tid = threadIdx.x;
  const unsigned wave = tid >> 6u;
  const unsigned lane = tid & 63u;
#if WEAVE_CU_WAVE_SPLIT != 3
  if (wave < 4u) return;
#endif
