// Common device kernels and host-side launch/measurement helpers for mb.hip.
#pragma once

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
