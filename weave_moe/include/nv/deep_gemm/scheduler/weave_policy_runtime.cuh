#pragma once
// =============================================================================
// CTA-0 policy publication / all-CTA consumption rail.
//
// The control object is a 64-byte aligned header in device global memory.  CTA
// 0 publishes a complete PolicyDecision, then release-stores the epoch.  Every
// other CTA acquire-loads the epoch and reads the decision.
// =============================================================================

#include <stdint.h>
#include <string.h>

#include <deep_gemm/scheduler/weave_cost_model.cuh>

#if defined(__HIPCC__) && !defined(__CUDACC__)
#include <hip/hip_runtime.h>
#endif

namespace weave {

static constexpr uint32_t kPolicyStatusOk = 1u;
static constexpr uint32_t kPolicyStatusInvalid = 2u;

WEAVE_HOST_DEVICE void reset_policy_control(PolicyControl* control) {
  if (control == nullptr) {
    return;
  }
#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__)
  memset(control, 0, sizeof(PolicyControl));
  control->magic = kPolicyMagic;
  control->version = kPolicyVersion;
#endif
}

WEAVE_HOST_DEVICE bool policy_is_valid(const PolicyDecision& d) {
  return d.magic == kPolicyMagic && d.version == kPolicyVersion && d.valid != 0u;
}

#if defined(__CUDACC__) || defined(__HIPCC__)
WEAVE_DEVICE uint32_t policy_load_acquire(const uint32_t* ptr) {
#if defined(__HIPCC__) && !defined(__CUDACC__)
  return __hip_atomic_load(const_cast<uint32_t*>(ptr), __ATOMIC_ACQUIRE,
                           __HIP_MEMORY_SCOPE_AGENT);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  uint32_t val;
  asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(val) : "l"(ptr) : "memory");
  return val;
#else
  return atomicAdd(const_cast<uint32_t*>(ptr), 0u);
#endif
}

WEAVE_DEVICE void policy_store_release(uint32_t* ptr, uint32_t value) {
#if defined(__HIPCC__) && !defined(__CUDACC__)
  __hip_atomic_store(ptr, value, __ATOMIC_RELEASE, __HIP_MEMORY_SCOPE_AGENT);
#elif defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 700)
  asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(ptr), "r"(value) : "memory");
#else
  atomicExch(ptr, value);
#endif
}

WEAVE_DEVICE uint64_t policy_clock64() {
#if defined(__HIPCC__) && !defined(__CUDACC__)
  return static_cast<uint64_t>(__builtin_amdgcn_s_memrealtime());
#else
  return clock64();
#endif
}

WEAVE_DEVICE PolicyDecision cta0_select_and_publish(
    PolicyControl* control,
    HardwareArch arch,
    const MeasuredProfile& prof,
    const WorkloadSpec& wl,
    const WeaveKnobs& knobs,
    const uint32_t* m_e,
    uint32_t dedup_pulls,
    uint32_t epoch) {
  const uint64_t t0 = policy_clock64();
  const PolicyDecision decision = cta0_select_policy(
      arch, prof, wl, knobs, m_e, dedup_pulls);
  const uint64_t t1 = policy_clock64();
  if (control == nullptr) {
    return decision;
  }
  control->magic = kPolicyMagic;
  control->version = kPolicyVersion;
  control->status = decision.valid ? kPolicyStatusOk : kPolicyStatusInvalid;
  control->decision_epoch = epoch;
  control->decision = decision;
  control->decision.selection_cycles = static_cast<uint32_t>(t1 - t0);
  control->epoch = epoch;
  policy_store_release(&control->published_epoch, epoch);
  return decision;
}

WEAVE_DEVICE PolicyDecision cta0_select_and_publish(
    PolicyControl* control,
    HardwareArch arch,
    const WorkloadSpec& wl,
    const WeaveKnobs& knobs,
    const uint32_t* m_e,
    uint32_t dedup_pulls,
    uint32_t scatter_count,
    uint32_t epoch,
    uint32_t unique_tokens = 0u) {
  (void)scatter_count;
  (void)unique_tokens;
  const MeasuredProfile prof = get_measured_profile(
      0u, knobs.block_m_l1, resolve_dispatch_warps(knobs, 4u));
  return cta0_select_and_publish(
      control, arch, prof, wl, knobs, m_e, dedup_pulls, epoch);
}

WEAVE_DEVICE PolicyDecision cta0_select_from_packed_hist(
    PolicyControl* control,
    HardwareArch arch,
    const MeasuredProfile& prof,
    const WorkloadSpec& wl,
    const WeaveKnobs& knobs,
    const uint64_t* packed_counts,
    uint32_t dedup_pulls,
    uint32_t epoch) {
  PolicyDecision invalid{};
  invalid.magic = kPolicyMagic;
  invalid.version = kPolicyVersion;
  if (control == nullptr) {
    return invalid;
  }
  if (packed_counts == nullptr || wl.local_experts > kMaxRuntimeExperts) {
    control->magic = kPolicyMagic;
    control->version = kPolicyVersion;
    control->status = kPolicyStatusInvalid;
    control->decision_epoch = epoch;
    control->decision = invalid;
    control->epoch = epoch;
    policy_store_release(&control->published_epoch, epoch);
    return invalid;
  }
  uint32_t total = 0u;
  for (uint32_t e = 0u; e < wl.local_experts; ++e) {
    const uint32_t count = static_cast<uint32_t>(packed_counts[e]);
    control->histogram[e] = count;
    total += count;
  }
  control->stats_ready_epoch = epoch;
  return cta0_select_and_publish(
      control, arch, prof, wl, knobs, control->histogram,
      dedup_pulls == 0u ? total : dedup_pulls, epoch);
}

WEAVE_DEVICE PolicyDecision cta0_select_from_packed_hist(
    PolicyControl* control,
    HardwareArch arch,
    const WorkloadSpec& wl,
    const WeaveKnobs& knobs,
    const uint64_t* packed_counts,
    uint32_t dedup_pulls,
    uint32_t scatter_count,
    uint32_t epoch,
    uint32_t publication_retries = 8u,
    uint32_t unique_tokens = 0u) {
  (void)scatter_count;
  (void)publication_retries;
  (void)unique_tokens;
  const MeasuredProfile prof = get_measured_profile(
      0u, knobs.block_m_l1, resolve_dispatch_warps(knobs, 4u));
  return cta0_select_from_packed_hist(
      control, arch, prof, wl, knobs, packed_counts, dedup_pulls, epoch);
}

WEAVE_DEVICE bool wait_policy_epoch(
    const PolicyControl* control,
    uint32_t epoch,
    uint32_t max_spins = 2000000u) {
  if (control == nullptr) {
    return false;
  }
  uint32_t spins = 0u;
  while (policy_load_acquire(&control->published_epoch) != epoch) {
    if (++spins > max_spins) {
      return false;
    }
#if defined(__HIPCC__) && !defined(__CUDACC__)
    if ((spins & 63u) == 0u) {
      __builtin_amdgcn_s_sleep(1);
    }
#else
    __nanosleep(32u);
#endif
  }
  return policy_is_valid(control->decision);
}

WEAVE_DEVICE bool wait_and_copy_policy(
    const PolicyControl* control,
    uint32_t epoch,
    PolicyDecision* out_decision,
    uint32_t max_spins = 2000000u) {
  if (out_decision == nullptr) {
    return false;
  }
  if (!wait_policy_epoch(control, epoch, max_spins)) {
    return false;
  }
  *out_decision = control->decision;
  return policy_is_valid(*out_decision);
}

WEAVE_DEVICE PolicyDecision load_published_policy(
    const PolicyControl* control) {
  PolicyDecision d{};
  if (control == nullptr) {
    return d;
  }
  (void)policy_load_acquire(&control->published_epoch);
  d = control->decision;
  return d;
}

WEAVE_DEVICE uint32_t load_active_reduce_warps(const PolicyControl* control) {
  if (control == nullptr) {
    return 0u;
  }
  (void)policy_load_acquire(&control->published_epoch);
  return control->decision.active_reduce_warps;
}

WEAVE_DEVICE uint32_t load_active_v_head(const PolicyControl* control) {
  if (control == nullptr) {
    return 0u;
  }
  (void)policy_load_acquire(&control->published_epoch);
  return control->decision.selected_v_head;
}

WEAVE_DEVICE uint32_t stream_reduce_stride(
    const PolicyControl* control, uint32_t with_reduce, uint32_t epi_only) {
  const PolicyDecision d = load_published_policy(control);
  if (!policy_is_valid(d)) {
    return with_reduce;
  }
  return d.active_reduce_warps > 0u ? with_reduce : epi_only;
}
#endif

}  // namespace weave
