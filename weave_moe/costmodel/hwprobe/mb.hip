// Weave hardware-primitive microbenchmarks for AMD CDNA3 (gfx942, wave64).
// This is intentionally a hand-written HIP counterpart of mb.cu, not hipify output.
// Output: one JSON object per line on stdout.  The legacy `nsm` and
// `inflight_B_per_warp` keys remain for reducer compatibility; on HIP they count
// CUs and bytes in flight per wave respectively (unit=cu, wave_size=64).
#include "mb_kernels.hpp"

static void run_p2p(bool write, bool all_pairs, const std::vector<int>& sms,
                    size_t vec_big, size_t vec_l2) {
  const char* nm = write ? "p2p_write" : "p2p_read";
  for (auto [d, e] : ordered_pairs(all_pairs)) {
    if (!g_access[d][e]) {
      emit_skip(nm, d, e, "peer_access");
      continue;
    }
    for (int nsm : sms) for (int wps : {1, 2, 4, 8}) for (int U : {1, 2, 4, 8, 16}) {
      if (nsm < 16 && U == 16) continue;
      for (int fp = 0; fp < (nsm == g_nsm && wps == 4 ? 2 : 1); ++fp) {
        size_t nvec = fp ? vec_big : vec_l2;
        int iters;
        Job j{d, write, Srcs{}, Dsts{}};
        j.s.p[0] = g_buf[e]; j.s.n = 1;
        j.d.p[0] = g_buf[e]; j.d.n = 1;
        double ms = run_jobs({j}, nvec, U, nsm, wps, 1.0, 5, &iters)[0];
        emit_bw(nm, d, e, nsm, wps, U, nvec * 16, iters, ms, 1);
      }
    }
  }
}

static void run_a2a(bool write, size_t vec_l2) {
  const char* nm = write ? "a2a_write" : "a2a_read";
  for (int nsm : cu_sweep({16, 32, 64, 96, 128})) for (int wps : {2, 4, 8}) for (int U : {2, 4, 8}) {
    std::vector<Job> jobs;
    std::vector<int> job_dev;
    std::vector<int> job_npeers;
    for (int d = 0; d < g_ndev; ++d) {
      Job j{d, write, Srcs{}, Dsts{}};
      int k = 0;
      for (int e = 1; e < g_ndev; ++e) {
        int q = (d + e) % g_ndev;
        if (!g_access[d][q]) continue;
        j.s.p[k] = g_buf[q];
        j.d.p[k] = g_buf[q] + vec_l2 * (d + 1);
        ++k;
      }
      j.s.n = k; j.d.n = k;
      if (k) {
        jobs.push_back(j); job_dev.push_back(d); job_npeers.push_back(k);
      } else {
        emit_skip(nm, d, -1, "no_peer_access");
      }
    }
    if (jobs.empty()) continue;
    int iters;
    auto ms = run_jobs(jobs, vec_l2, U, nsm, wps, 1.0, 5, &iters);
    for (size_t i = 0; i < jobs.size(); ++i)
      emit_bw(nm, job_dev[i], -1, nsm, wps, U, vec_l2 * 16, iters, ms[i], job_npeers[i]);
  }
}

struct ChainSpec { size_t stride, nodes; const char* tag; };
static void prepare_chain(int target, const ChainSpec& c, const std::vector<size_t>& idx,
                          const std::vector<unsigned long long>& val) {
  CK(hipSetDevice(target));
  size_t* d_idx;
  unsigned long long* d_val;
  CK(hipMalloc(&d_idx, c.nodes * sizeof(size_t)));
  CK(hipMalloc(&d_val, c.nodes * sizeof(unsigned long long)));
  CK(hipMemcpy(d_idx, idx.data(), c.nodes * sizeof(size_t), hipMemcpyHostToDevice));
  CK(hipMemcpy(d_val, val.data(), c.nodes * sizeof(unsigned long long), hipMemcpyHostToDevice));
  init_chain_kernel<<<(unsigned)((c.nodes + 255) / 256), 256>>>(
      (unsigned long long*)g_buf[target], d_idx, d_val, c.nodes);
  CK(hipGetLastError());
  CK(hipDeviceSynchronize());
  CK(hipFree(d_idx));
  CK(hipFree(d_val));
}

static void run_latency(bool all_pairs) {
  for (ChainSpec c : {ChainSpec{65536 / 8, 24000, "hbm_cold"},
                      ChainSpec{4096 / 8, 2048, "l2_warm"}}) {
    std::vector<size_t> perm(c.nodes);
    for (size_t i = 0; i < c.nodes; ++i) perm[i] = i;
    srand(12345);
    for (size_t i = c.nodes - 1; i > 0; --i) std::swap(perm[i], perm[rand() % (i + 1)]);
    std::vector<size_t> idx(c.nodes);
    std::vector<unsigned long long> val(c.nodes);
    for (size_t i = 0; i < c.nodes; ++i) {
      idx[i] = perm[i] * c.stride;
      val[i] = perm[(i + 1) % c.nodes] * c.stride;
    }

    std::vector<std::pair<int, int>> targets = {{0, 0}};
    auto peers = ordered_pairs(all_pairs);
    targets.insert(targets.end(), peers.begin(), peers.end());
    for (auto [dev, target] : targets) {
      if (dev != target && !g_access[dev][target]) {
        emit_skip("lat", dev, target, "peer_access");
        continue;
      }
      prepare_chain(target, c, idx, val);
      CK(hipSetDevice(dev));
      unsigned long long* out;
      CK(hipMalloc(&out, 16));
      int hops = (int)std::min<size_t>(20000, c.nodes);
      unsigned long long ho[2];
      chase_kernel<<<1, 1>>>((unsigned long long*)g_buf[target], (unsigned long long)idx[0], hops, out);
      CK(hipGetLastError());
      CK(hipDeviceSynchronize());
      CK(hipMemcpy(ho, out, 16, hipMemcpyDeviceToHost));
      double first = ticks_to_ns(ho[0], dev) / hops;
      chase_kernel<<<1, 1>>>((unsigned long long*)g_buf[target], (unsigned long long)idx[0], hops, out);
      CK(hipGetLastError());
      CK(hipDeviceSynchronize());
      CK(hipMemcpy(ho, out, 16, hipMemcpyDeviceToHost));
      double second = ticks_to_ns(ho[0], dev) / hops;
      printf("{\"test\":\"lat\",\"dev\":%d,\"peer\":%d,\"chain\":\"%s\",\"target\":\"%s\","
             "\"hops\":%d,\"wall_clock_khz\":%d,\"ns_per_hop_first_pass\":%.1f,"
             "\"ns_per_hop_second_pass\":%.1f}\n",
             dev, target, c.tag, dev == target ? "local" : "peer", hops,
             g_wall_khz[dev], first, second);
      fflush(stdout);
      CK(hipFree(out));
    }
  }
}

static void run_flag(bool all_pairs) {
  unsigned* flags[8];
  unsigned long long* timers[8];
  for (int d = 0; d < g_ndev; ++d) {
    CK(hipSetDevice(d));
    CK(hipMalloc(&flags[d], 256));
    CK(hipMemset(flags[d], 0, 256));
    CK(hipMalloc(&timers[d], 16));
  }
  const int iters = 20000;
  for (auto [d, e] : ordered_pairs(all_pairs)) {
    if (!g_access[d][e] || !g_access[e][d]) {
      emit_skip("flag", d, e, "bidirectional_peer_access");
      continue;
    }
    for (int rep = 0; rep < 3; ++rep) {
      CK(hipSetDevice(d)); CK(hipMemset(flags[d], 0, 4)); CK(hipDeviceSynchronize());
      CK(hipSetDevice(e)); CK(hipMemset(flags[e], 0, 4)); CK(hipDeviceSynchronize());
      CK(hipSetDevice(e)); pingpong<<<1, 1>>>(flags[e], flags[d], iters, 0, timers[e]);
      CK(hipGetLastError());
      CK(hipSetDevice(d)); pingpong<<<1, 1>>>(flags[d], flags[e], iters, 1, timers[d]);
      CK(hipGetLastError());
      CK(hipDeviceSynchronize());
      CK(hipSetDevice(e)); CK(hipDeviceSynchronize());
      unsigned long long ticks;
      CK(hipSetDevice(d)); CK(hipMemcpy(&ticks, timers[d], 8, hipMemcpyDeviceToHost));
      double rtt = ticks_to_ns(ticks, d) / iters;
      printf("{\"test\":\"flag\",\"dev\":%d,\"peer\":%d,\"rep\":%d,\"wall_clock_khz\":%d,"
             "\"rtt_ns\":%.1f,\"one_way_ns\":%.1f}\n",
             d, e, rep, g_wall_khz[d], rtt, rtt / 2.0);
      fflush(stdout);
    }
  }
  for (int d = 0; d < g_ndev; ++d) {
    CK(hipSetDevice(d)); CK(hipFree(flags[d])); CK(hipFree(timers[d]));
  }
}

int main(int argc, char** argv) {
  std::string only = "all";
  bool all_pairs = false;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--all-pairs") all_pairs = true;
    else if (arg.rfind("--", 0) == 0) {
      fprintf(stderr, "unknown option: %s\n", arg.c_str());
      return 2;
    } else only = arg;
  }
  CK(hipGetDeviceCount(&g_ndev));
  if (g_ndev > 8) g_ndev = 8;
  hipDeviceProp_t p;
  CK(hipGetDeviceProperties(&p, 0));
  g_nsm = p.multiProcessorCount;
  std::string gcn = p.gcnArchName;
  size_t colon = gcn.find(':');
  if (colon != std::string::npos) gcn.resize(colon);
  char bdf[32];
  CK(hipDeviceGetPCIBusId(bdf, sizeof(bdf), 0));
  CK(hipDeviceGetAttribute(&g_wall_khz[0], hipDeviceAttributeWallClockRate, 0));
  if (g_wall_khz[0] <= 0) {
    fprintf(stderr, "invalid HIP wall clock rate on device 0: %d kHz\n", g_wall_khz[0]);
    return 1;
  }
  printf("{\"test\":\"info\",\"name\":\"%s\",\"cc\":\"%s\",\"gcn_arch\":\"%s\","
         "\"nsm\":%d,\"ndev\":%d,\"l2_MB\":%.1f,\"smem_per_sm\":%zu,"
         "\"unit\":\"cu\",\"wave_size\":64,\"pci_bdf\":\"%s\",\"wall_clock_khz\":%d,"
         "\"tool\":\"hwprobe/mb.hip\"}\n",
         p.name, gcn.c_str(), gcn.c_str(), g_nsm, g_ndev, p.l2CacheSize / 1048576.0,
         (size_t)p.sharedMemPerMultiprocessor, bdf, g_wall_khz[0]);
  fflush(stdout);

  g_buf_bytes = (size_t)2 << 30;
  g_buf.resize(g_ndev);
  for (int d = 0; d < g_ndev; ++d) {
    CK(hipSetDevice(d));
    hipDeviceProp_t dp;
    CK(hipGetDeviceProperties(&dp, d));
    CK(hipDeviceGetPCIBusId(bdf, sizeof(bdf), d));
    if (d) {
      CK(hipDeviceGetAttribute(&g_wall_khz[d], hipDeviceAttributeWallClockRate, d));
      if (g_wall_khz[d] <= 0) {
        fprintf(stderr, "invalid HIP wall clock rate on device %d: %d kHz\n", d, g_wall_khz[d]);
        return 1;
      }
    }
    printf("{\"test\":\"device\",\"dev\":%d,\"name\":\"%s\",\"pci_bdf\":\"%s\","
           "\"nsm\":%d,\"unit\":\"cu\",\"wave_size\":64,\"wall_clock_khz\":%d}\n",
           d, dp.name, bdf, dp.multiProcessorCount, g_wall_khz[d]);
    CK(hipMalloc(&g_buf[d], g_buf_bytes));
    CK(hipMemset(g_buf[d], 1, g_buf_bytes));
    CK(hipMalloc(&g_sink[d], 64));
    for (int e = 0; e < g_ndev; ++e) if (e != d) {
      CK(hipDeviceCanAccessPeer(&g_access[d][e], d, e));
      if (g_access[d][e]) {
        hipError_t r = hipDeviceEnablePeerAccess(e, 0);
        if (r != hipSuccess && r != hipErrorPeerAccessAlreadyEnabled) CK(r);
        hipGetLastError();
      }
    }
  }
  for (int d = 0; d < g_ndev; ++d) for (int e = 0; e < g_ndev; ++e) if (d != e) {
    printf("{\"test\":\"peer_access\",\"dev\":%d,\"peer\":%d,\"can_access\":%d}\n",
           d, e, g_access[d][e]);
  }
  fflush(stdout);
  for (int d = 0; d < g_ndev; ++d) {
    CK(hipSetDevice(d));
    CK(hipDeviceSynchronize());
  }

  const size_t vec_big = g_buf_bytes / 16;
  const size_t vec_l2 = ((size_t)32 << 20) / 16;
  const std::vector<int> sms = cu_sweep({1, 2, 4, 8, 16, 32, 64, 96, 128});

  if (only == "all" || only == "hbm") {
    for (int nsm : sms) for (int wps : {8, 16}) {
      int U = 8, iters;
      Srcs s{}; s.p[0] = g_buf[0]; s.n = 1;
      double ms = run_jobs({Job{0, false, s, Dsts{}}}, vec_big, U, nsm, wps, 2.0, 5, &iters)[0];
      emit_bw("hbm_read", 0, 0, nsm, wps, U, g_buf_bytes, iters, ms, 0);
    }
  }
  if (only == "all" || only == "copy") {
    CK(hipSetDevice(0));
    Vec4* dst;
    CK(hipMalloc(&dst, g_buf_bytes));
    for (int fan : {1, 2, 3}) {
      hipEvent_t a, b;
      CK(hipEventCreate(&a)); CK(hipEventCreate(&b));
      int iters = 64;
      std::vector<float> v;
      for (int r = 0; r < 6; ++r) {
        CK(hipEventRecord(a));
        copy_kernel<4><<<g_nsm, 64 * 16>>>(g_buf[0], dst, vec_big, iters, fan);
        CK(hipGetLastError());
        CK(hipEventRecord(b));
        CK(hipEventSynchronize(b));
        float t;
        CK(hipEventElapsedTime(&t, a, b));
        if (r) v.push_back(t);
      }
      std::sort(v.begin(), v.end());
      double ms = v[v.size() / 2];
      double rd = (double)g_nsm * 16 * iters * 4 * 1024.0;
      printf("{\"test\":\"copy\",\"dev\":0,\"unit\":\"cu\",\"wave_size\":64,\"fan\":%d,"
             "\"read_bytes\":%.0f,\"write_bytes\":%.0f,\"ms\":%.4f,"
             "\"GBps_rd_plus_wr\":%.2f,\"GBps_src_rows\":%.2f}\n",
             fan, rd, rd * fan, ms, rd * (1 + fan) / (ms * 1e6), rd / (ms * 1e6));
      fflush(stdout);
      CK(hipEventDestroy(a)); CK(hipEventDestroy(b));
    }
    CK(hipFree(dst));
  }
  if (g_ndev >= 2) {
    if (only == "all" || only == "p2p_read") run_p2p(false, all_pairs, sms, vec_big, vec_l2);
    if (only == "all" || only == "p2p_write") run_p2p(true, all_pairs, sms, vec_big, vec_l2);
    if (only == "all" || only == "a2a_read") run_a2a(false, vec_l2);
    if (only == "all" || only == "a2a_write") run_a2a(true, vec_l2);
    if (only == "all" || only == "lat") run_latency(all_pairs);
    if (only == "all" || only == "flag") run_flag(all_pairs);
  }
  return 0;
}
