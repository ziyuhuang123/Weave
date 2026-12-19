// Weave hardware-primitive microbenchmarks for AMD CDNA3 (gfx942, wave64).
// This is intentionally a hand-written HIP counterpart of mb.cu, not hipify output.
// Output: one JSON object per line on stdout.  The legacy `nsm` and
// `inflight_B_per_warp` keys remain for reducer compatibility; on HIP they count
// CUs and bytes in flight per wave respectively (unit=cu, wave_size=64).
#include <hip/hip_runtime.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <utility>
#include <vector>

#define CK(x) do { hipError_t e_ = (x); if (e_ != hipSuccess) { \
  fprintf(stderr, "HIP %s at %s:%d\n", hipGetErrorString(e_), __FILE__, __LINE__); exit(1); } } while (0)

using Vec4 = unsigned __attribute__((ext_vector_type(4)));

// No wait in ld16/st16: callers issue U independent operations before waiting.
__device__ __forceinline__ Vec4 ld16(const Vec4* p) {
  Vec4 r;
  asm volatile("global_load_dwordx4 %0, %1, off\n" : "=&v"(r) : "v"(p) : "memory");
  return r;
}
__device__ __forceinline__ void st16(Vec4* p, Vec4 v) {
  asm volatile("global_store_dwordx4 %0, %1, off\n" :: "v"(p), "v"(v) : "memory");
}
__device__ __forceinline__ void wait_loads() {
  asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
}

struct Srcs { const Vec4* p[8]; int n; };
struct Dsts { Vec4* p[8]; int n; };

// Each wave issues U independent 16B loads per lane.  q = U*64*16 = U*1024
// bytes in flight per wave; all U loads are outstanding before one vmcnt wait.
template <int U>
__global__ void read_kernel(Srcs s, size_t nvec, int iters, size_t offset_vec, unsigned* sink) {
  const int lane = threadIdx.x & 63;
  const size_t gw = (size_t)blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6);
  const size_t tw = (size_t)gridDim.x * (blockDim.x >> 6);
  const Vec4* src = s.p[gw % s.n];
  unsigned acc = 0;
  for (int it = 0; it < iters; ++it) {
    size_t base = ((size_t)it * tw + gw) * (U * 64) + offset_vec;
    Vec4 r[U];
#pragma unroll
    for (int u = 0; u < U; ++u) r[u] = ld16(src + ((base + u * 64 + lane) & (nvec - 1)));
    wait_loads();
#pragma unroll
    for (int u = 0; u < U; ++u) acc ^= r[u][0] ^ r[u][1] ^ r[u][2] ^ r[u][3];
  }
  if (acc == 0x9e3779b9u) sink[0] = acc;
}

template <int U>
__global__ void write_kernel(Dsts d, size_t nvec, int iters, size_t offset_vec) {
  const int lane = threadIdx.x & 63;
  const size_t gw = (size_t)blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6);
  const size_t tw = (size_t)gridDim.x * (blockDim.x >> 6);
  Vec4* dst = d.p[gw % d.n];
  Vec4 v = {(unsigned)gw, (unsigned)lane, 1u, 2u};
  for (int it = 0; it < iters; ++it) {
    size_t base = ((size_t)it * tw + gw) * (U * 64) + offset_vec;
#pragma unroll
    for (int u = 0; u < U; ++u) st16(dst + ((base + u * 64 + lane) & (nvec - 1)), v);
  }
}

// Local copy: each wave reads U*1024 bytes per round and writes to fan destinations.
template <int U>
__global__ void copy_kernel(const Vec4* src, Vec4* dst, size_t nvec, int iters, int fan) {
  const int lane = threadIdx.x & 63;
  const size_t gw = (size_t)blockIdx.x * (blockDim.x >> 6) + (threadIdx.x >> 6);
  const size_t tw = (size_t)gridDim.x * (blockDim.x >> 6);
  for (int it = 0; it < iters; ++it) {
    size_t base = ((size_t)it * tw + gw) * (U * 64);
    Vec4 r[U];
#pragma unroll
    for (int u = 0; u < U; ++u) r[u] = ld16(src + ((base + u * 64 + lane) & (nvec - 1)));
    wait_loads();
    for (int f = 0; f < fan; ++f) {
      size_t o = base + (size_t)f * (nvec / 4);
#pragma unroll
      for (int u = 0; u < U; ++u) st16(dst + ((o + u * 64 + lane) & (nvec - 1)), r[u]);
    }
  }
}

// Dependent loads are deliberately different from bandwidth loads: every hop
// waits for its result because the next address depends on it.
__global__ void chase_kernel(const unsigned long long* chain, unsigned long long start,
                             int hops, unsigned long long* out) {
  unsigned long long idx = start;
  unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
  for (int i = 0; i < hops; ++i) {
    unsigned long long nxt;
    asm volatile("global_load_dwordx2 %0, %1, off\n" : "=&v"(nxt) : "v"(chain + idx) : "memory");
    asm volatile("s_waitcnt vmcnt(0)\n" ::: "memory");
    idx = nxt;
  }
  unsigned long long t1 = __builtin_amdgcn_s_memrealtime();
  out[0] = t1 - t0;  // ticks; host converts with hipDeviceAttributeWallClockRate
  out[1] = idx;
}

__global__ void init_chain_kernel(unsigned long long* chain, const size_t* idx,
                                  const unsigned long long* val, size_t n) {
  size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) chain[idx[i]] = val[i];
}

__device__ __forceinline__ void st_rel_sys(unsigned* p, unsigned v) {
  __hip_atomic_store(p, v, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__device__ __forceinline__ unsigned ld_acq_sys(const unsigned* p) {
  return __hip_atomic_load(const_cast<unsigned*>(p), __ATOMIC_ACQUIRE, __HIP_MEMORY_SCOPE_SYSTEM);
}
__global__ void pingpong(unsigned* my_flag, unsigned* peer_flag, int iters,
                         int initiator, unsigned long long* out) {
  unsigned long long t0 = __builtin_amdgcn_s_memrealtime();
  for (int i = 1; i <= iters; ++i) {
    if (initiator) {
      st_rel_sys(peer_flag, (unsigned)i);
      while (ld_acq_sys(my_flag) != (unsigned)i) {}
    } else {
      while (ld_acq_sys(my_flag) != (unsigned)i) {}
      st_rel_sys(peer_flag, (unsigned)i);
    }
  }
  unsigned long long t1 = __builtin_amdgcn_s_memrealtime();
  out[0] = t1 - t0;  // ticks; converted on the initiator device
}

static int g_ndev = 0, g_nsm = 0;  // g_nsm is a CU count on HIP; key stays nsm.
static int g_wall_khz[8] = {};
static int g_access[8][8] = {};
static std::vector<Vec4*> g_buf;
static size_t g_buf_bytes = 0;
static unsigned* g_sink[8];

static double ticks_to_ns(unsigned long long ticks, int dev) {
  return (double)ticks * 1.0e6 / (double)g_wall_khz[dev];
}

template <int U>
static void launch_read(int dev, Srcs s, size_t nvec, int nsm, int wps, int iters,
                        size_t off, hipStream_t st) {
  CK(hipSetDevice(dev));
  read_kernel<U><<<nsm, 64 * wps, 0, st>>>(s, nvec, iters, off, g_sink[dev]);
}
template <int U>
static void launch_write(int dev, Dsts d, size_t nvec, int nsm, int wps, int iters,
                         size_t off, hipStream_t st) {
  CK(hipSetDevice(dev));
  write_kernel<U><<<nsm, 64 * wps, 0, st>>>(d, nvec, iters, off);
}
static void dispatch_read(int U, int dev, Srcs s, size_t nvec, int nsm, int wps,
                          int iters, size_t off, hipStream_t st) {
  switch (U) {
    case 1: launch_read<1>(dev, s, nvec, nsm, wps, iters, off, st); break;
    case 2: launch_read<2>(dev, s, nvec, nsm, wps, iters, off, st); break;
    case 4: launch_read<4>(dev, s, nvec, nsm, wps, iters, off, st); break;
    case 8: launch_read<8>(dev, s, nvec, nsm, wps, iters, off, st); break;
    default: launch_read<16>(dev, s, nvec, nsm, wps, iters, off, st); break;
  }
}
static void dispatch_write(int U, int dev, Dsts d, size_t nvec, int nsm, int wps,
                           int iters, size_t off, hipStream_t st) {
  switch (U) {
    case 1: launch_write<1>(dev, d, nvec, nsm, wps, iters, off, st); break;
    case 2: launch_write<2>(dev, d, nvec, nsm, wps, iters, off, st); break;
    case 4: launch_write<4>(dev, d, nvec, nsm, wps, iters, off, st); break;
    case 8: launch_write<8>(dev, d, nvec, nsm, wps, iters, off, st); break;
    default: launch_write<16>(dev, d, nvec, nsm, wps, iters, off, st); break;
  }
}

struct Job { int dev; bool write; Srcs s; Dsts d; };
static std::vector<double> run_jobs(const std::vector<Job>& jobs, size_t nvec, int U,
                                    int nsm, int wps, double target_ms, int reps,
                                    int* iters_out) {
  const int n = (int)jobs.size();
  std::vector<hipStream_t> st(n);
  std::vector<hipEvent_t> e0(n), e1(n);
  for (int i = 0; i < n; ++i) {
    CK(hipSetDevice(jobs[i].dev));
    CK(hipStreamCreate(&st[i]));
    CK(hipEventCreate(&e0[i]));
    CK(hipEventCreate(&e1[i]));
  }
  auto once = [&](int iters, size_t off, std::vector<double>& ms) {
    for (int i = 0; i < n; ++i) {
      CK(hipSetDevice(jobs[i].dev));
      CK(hipEventRecord(e0[i], st[i]));
      if (jobs[i].write) dispatch_write(U, jobs[i].dev, jobs[i].d, nvec, nsm, wps, iters, off, st[i]);
      else dispatch_read(U, jobs[i].dev, jobs[i].s, nvec, nsm, wps, iters, off, st[i]);
      CK(hipEventRecord(e1[i], st[i]));
    }
    for (int i = 0; i < n; ++i) {
      CK(hipSetDevice(jobs[i].dev));
      CK(hipEventSynchronize(e1[i]));
      float t;
      CK(hipEventElapsedTime(&t, e0[i], e1[i]));
      ms[i] = t;
    }
  };
  std::vector<double> ms(n);
  int iters = 4;
  once(iters, 0, ms);
  double mx = *std::max_element(ms.begin(), ms.end());
  iters = std::max(4, std::min(200000, (int)(iters * target_ms / std::max(mx, 1e-3))));
  std::vector<std::vector<double>> all(n);
  for (int r = 0; r < reps; ++r) {
    once(iters, (size_t)r * 7919 * 4096 % nvec, ms);
    for (int i = 0; i < n; ++i) all[i].push_back(ms[i]);
  }
  std::vector<double> med(n);
  for (int i = 0; i < n; ++i) {
    std::sort(all[i].begin(), all[i].end());
    med[i] = all[i][all[i].size() / 2];
  }
  for (int i = 0; i < n; ++i) {
    CK(hipSetDevice(jobs[i].dev));
    CK(hipStreamDestroy(st[i]));
    CK(hipEventDestroy(e0[i]));
    CK(hipEventDestroy(e1[i]));
  }
  *iters_out = iters;
  return med;
}

static void emit_bw(const char* test, int dev, int peer, int nsm, int wps, int U,
                    size_t foot, int iters, double ms, int npeers) {
  const double bytes = (double)nsm * wps * iters * U * 1024.0;
  printf("{\"test\":\"%s\",\"dev\":%d,\"peer\":%d,\"nsm\":%d,\"wps\":%d,\"U\":%d,"
         "\"inflight_B_per_warp\":%d,\"inflight_B_per_wave\":%d,\"unit\":\"cu\",\"wave_size\":64,"
         "\"footprint_MB\":%.1f,\"npeers\":%d,\"bytes\":%.0f,\"ms\":%.4f,\"GBps\":%.2f}\n",
         test, dev, peer, nsm, wps, U, U * 1024, U * 1024, foot / 1048576.0,
         npeers, bytes, ms, bytes / (ms * 1e6));
  fflush(stdout);
}

static void emit_skip(const char* test, int dev, int peer, const char* reason) {
  printf("{\"test\":\"%s\",\"dev\":%d,\"peer\":%d,\"skipped\":\"%s\"}\n",
         test, dev, peer, reason);
  fflush(stdout);
}

static std::vector<std::pair<int, int>> ordered_pairs(bool all_pairs) {
  std::vector<std::pair<int, int>> pairs;
  if (all_pairs) {
    for (int d = 0; d < g_ndev; ++d)
      for (int e = 0; e < g_ndev; ++e)
        if (d != e) pairs.push_back({d, e});
  } else if (g_ndev >= 2) {
    pairs.push_back({0, 1});
  }
  return pairs;
}

static std::vector<int> cu_sweep(std::vector<int> values) {
  values.erase(std::remove_if(values.begin(), values.end(), [](int n) { return n > g_nsm; }), values.end());
  values.push_back(g_nsm);
  std::sort(values.begin(), values.end());
  values.erase(std::unique(values.begin(), values.end()), values.end());
  return values;
}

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
