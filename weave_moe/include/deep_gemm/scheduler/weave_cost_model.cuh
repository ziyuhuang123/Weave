#pragma once
// =============================================================================
// Weave CTA-0 on-device runtime policy (driven strictly by JIT-injected L0/L1
// measured profiles from weave_moe/mega/costmodel.py).
//
// Only runtime-switchable decisions are retained:
//   * selected_r_mask:     active pull warps per SM after head_pull_end
//   * selected_v_head:     head-pull token window (0 = single-phase full pull)
//   * active_reduce_warps: dedicated Middle streaming Reduce warp gate
//
// All Table I hardcoded hardware specs, candidate tables, 48 us handoff
// penalty, and unread fields have been removed.
// =============================================================================

#include <math.h>
#include <stdint.h>

#include <deep_gemm/scheduler/weave_knobs.cuh>

#ifndef WEAVE_CTA0_PROFILE_VALID
#define WEAVE_CTA0_PROFILE_VALID 0
#endif
#ifndef WEAVE_CTA0_B_HBM_GBPS
#define WEAVE_CTA0_B_HBM_GBPS 0.0f
#endif
#ifndef WEAVE_CTA0_B_COPY_GBPS
#define WEAVE_CTA0_B_COPY_GBPS 0.0f
#endif
#ifndef WEAVE_CTA0_B_IN_FULL_GBPS
#define WEAVE_CTA0_B_IN_FULL_GBPS 0.0f
#endif
#ifndef WEAVE_CTA0_B_IN_MID_GBPS
#define WEAVE_CTA0_B_IN_MID_GBPS 0.0f
#endif
#ifndef WEAVE_CTA0_MID_WARPS
#define WEAVE_CTA0_MID_WARPS 0u
#endif
#ifndef WEAVE_CTA0_L_PEER_US
#define WEAVE_CTA0_L_PEER_US 0.0f
#endif
#ifndef WEAVE_CTA0_L_FLAG_US
#define WEAVE_CTA0_L_FLAG_US 0.0f
#endif
#ifndef WEAVE_CTA0_TAU_US
#define WEAVE_CTA0_TAU_US 0.0f
#endif
#ifndef WEAVE_CTA0_TAU_EXTRA_US
#define WEAVE_CTA0_TAU_EXTRA_US 0.0f
#endif
#ifndef WEAVE_CTA0_GAMMA_US
#define WEAVE_CTA0_GAMMA_US 0.0f
#endif
#ifndef WEAVE_CTA0_T0_US
#define WEAVE_CTA0_T0_US 0.0f
#endif

namespace weave {

static constexpr uint32_t kPolicyMagic = 0x57415645u;  // "WEAVE"
static constexpr uint32_t kPolicyVersion = 5u;
static constexpr uint32_t kMaxRuntimeExperts = 256u;

struct WorkloadSpec {
  uint32_t local_experts;
  uint32_t hidden;
  uint32_t intermediate;
};

struct MeasuredProfile {
  uint32_t has_measured_profile;
  uint32_t num_sms;
  uint32_t block_m;
  uint32_t dispatch_warps_full;
  uint32_t dispatch_warps_mid;
  float b_hbm_gbps;
  float b_copy_gbps;
  float b_in_full_gbps;
  float b_in_mid_gbps;
  float l_peer_us;
  float l_flag_us;
  float tau_us;
  float tau_extra_us;
  float gamma_us;
  float t0_us;
};

struct PolicyDecision {
  uint32_t magic;
  uint32_t version;
  uint32_t arch;
  uint32_t valid;
  uint32_t selected_r_mask;
  uint32_t selected_v_head;
  uint32_t active_reduce_warps;
  uint32_t selection_cycles;
};

struct alignas(64) PolicyControl {
  uint32_t magic;
  uint32_t version;
  uint32_t epoch;
  uint32_t published_epoch;
  uint32_t status;
  uint32_t stats_ready_epoch;
  uint32_t decision_epoch;
  uint32_t reserved0;
  PolicyDecision decision;
  uint32_t histogram[kMaxRuntimeExperts];
};

WEAVE_HOST_DEVICE constexpr uint32_t ceil_div_u32(uint32_t n, uint32_t d) {
  return d == 0u ? 0u : (n + d - 1u) / d;
}

WEAVE_HOST_DEVICE constexpr uint32_t align_up_u32(uint32_t n, uint32_t a) {
  return a == 0u ? n : ceil_div_u32(n, a) * a;
}

WEAVE_HOST_DEVICE constexpr float precision_byte_width(
    PrecisionMode precision, bool activation) {
  if (precision == PrecisionMode::FP8xFP4) {
    return activation ? 0.5625f : 0.5f;
  }
  if (precision == PrecisionMode::NVFP4) {
    return 0.5625f;
  }
  if (precision == PrecisionMode::FP8xFP8) {
    return 1.03125f;
  }
  return activation ? 2.03125f : 2.0f;
}

WEAVE_HOST_DEVICE MeasuredProfile get_measured_profile(
    uint32_t num_sms = 0u,
    uint32_t block_m = 0u,
    uint32_t dispatch_warps = 0u) {
  MeasuredProfile p{};
  p.has_measured_profile = static_cast<uint32_t>(WEAVE_CTA0_PROFILE_VALID);
  p.num_sms = num_sms;
  p.block_m = block_m;
  p.dispatch_warps_full = dispatch_warps;
  p.dispatch_warps_mid = static_cast<uint32_t>(WEAVE_CTA0_MID_WARPS);
  p.b_hbm_gbps = static_cast<float>(WEAVE_CTA0_B_HBM_GBPS);
  p.b_copy_gbps = static_cast<float>(WEAVE_CTA0_B_COPY_GBPS);
  p.b_in_full_gbps = static_cast<float>(WEAVE_CTA0_B_IN_FULL_GBPS);
  p.b_in_mid_gbps = static_cast<float>(WEAVE_CTA0_B_IN_MID_GBPS);
  p.l_peer_us = static_cast<float>(WEAVE_CTA0_L_PEER_US);
  p.l_flag_us = static_cast<float>(WEAVE_CTA0_L_FLAG_US);
  p.tau_us = static_cast<float>(WEAVE_CTA0_TAU_US);
  p.tau_extra_us = static_cast<float>(WEAVE_CTA0_TAU_EXTRA_US);
  p.gamma_us = static_cast<float>(WEAVE_CTA0_GAMMA_US);
  p.t0_us = static_cast<float>(WEAVE_CTA0_T0_US);
  return p;
}

WEAVE_HOST_DEVICE PolicyDecision cta0_select_policy(
    HardwareArch arch,
    const MeasuredProfile& prof,
    const WorkloadSpec& wl,
    const WeaveKnobs& knobs,
    const uint32_t* m_e,
    uint32_t dedup_pulls) {
  const uint32_t full_warps = prof.dispatch_warps_full > 0u
      ? prof.dispatch_warps_full : resolve_dispatch_warps(knobs, 4u);
  const uint32_t comp_units = r_comp_units(default_r_mask_for_arch(arch));
  const uint32_t groups = r_groups(default_r_mask_for_arch(arch));
  const uint32_t explicit_v_head =
      (has_override(knobs, kOverrideVHead) && knobs.override_v_head != kAutoU32)
          ? knobs.override_v_head : 0u;
  const uint32_t rw = resolve_reduce_warps(knobs);

  PolicyDecision d{};
  d.magic = kPolicyMagic;
  d.version = kPolicyVersion;
  d.arch = static_cast<uint32_t>(arch);
  d.valid = 1u;

  if (!knobs.enable_runtime_cost_model ||
      has_override(knobs, kOverrideSpatial) ||
      prof.has_measured_profile == 0u) {
    const uint32_t pull_warps = has_override(knobs, kOverrideSpatial)
        ? r_comm_units(knobs.override_r_mask) : full_warps;
    d.selected_r_mask = encode_r_mask(pull_warps, comp_units, groups, false);
    d.selected_v_head = explicit_v_head;
    d.active_reduce_warps = rw;
    return d;
  }

  const uint32_t bm = prof.block_m > 0u ? prof.block_m
      : (knobs.block_m_l1 > 0u ? knobs.block_m_l1
         : (knobs.block_m_fixed > 0u ? knobs.block_m_fixed : 64u));

  uint32_t total = 0u, active = 0u, max_n = 0u, k_tiles = 0u;
  if (m_e != nullptr) {
    for (uint32_t e = 0u; e < wl.local_experts; ++e) {
      const uint32_t m = m_e[e];
      if (m == 0u) continue;
      total += m;
      ++active;
      if (m > max_n) max_n = m;
      k_tiles += ceil_div_u32(m, bm);
    }
  }

  const uint32_t pulls = dedup_pulls > 0u ? dedup_pulls : total;
  const PrecisionMode prec = static_cast<PrecisionMode>(knobs.precision_mode);
  const float a_bytes = precision_byte_width(prec, true);
  const float w_bytes = precision_byte_width(prec, false);
  const float out_bytes = 2.0f;
  const float h = static_cast<float>(wl.hidden);
  const float i = static_cast<float>(wl.intermediate);

  const float v_mem_bytes =
      static_cast<float>(active) * 3.0f * h * i * w_bytes +
      static_cast<float>(total) * a_bytes * (h + i);
  float t_comp_us = 0.0f;
  if (prof.tau_us > 0.0f) {
    const uint32_t extra_tiles = k_tiles > active ? (k_tiles - active) : 0u;
    t_comp_us = prof.tau_us * static_cast<float>(active) +
                prof.tau_extra_us * static_cast<float>(extra_tiles);
  } else if (prof.b_hbm_gbps > 0.0f) {
    t_comp_us = v_mem_bytes / (prof.b_hbm_gbps * 1000.0f);
  }

  uint32_t v_head = explicit_v_head;
  if (!has_override(knobs, kOverrideVHead) && pulls > 0u && prof.b_in_full_gbps > 0.0f) {
    const float row_bytes = h * a_bytes;
    const float bdp_bytes =
        prof.b_in_full_gbps * 1000.0f * (prof.l_peer_us + prof.l_flag_us);
    const uint32_t bdp_tokens = row_bytes > 0.0f
        ? static_cast<uint32_t>(ceilf(bdp_bytes / row_bytes)) : 0u;
    const uint32_t wave_tokens =
        (prof.num_sms > 0u ? prof.num_sms : 1u) * full_warps;
    uint32_t cand = bdp_tokens > wave_tokens ? bdp_tokens : wave_tokens;
    if (active > 0u &&
        static_cast<uint64_t>(max_n) * static_cast<uint64_t>(active) >=
            2ull * static_cast<uint64_t>(total)) {
      const uint32_t hot_cap = bm > 32u ? bm : 32u;
      if (cand > hot_cap) cand = hot_cap;
    }
    if (cand > pulls) cand = pulls;
    v_head = align_up_u32(cand, 32u);
  }

  uint32_t active_pull_warps = full_warps;
  if (prof.dispatch_warps_mid > 0u &&
      prof.dispatch_warps_mid < full_warps &&
      prof.b_in_full_gbps > 0.0f &&
      prof.b_in_mid_gbps >= 0.85f * prof.b_in_full_gbps &&
      pulls > v_head &&
      t_comp_us > 0.0f) {
    const uint32_t rem_pulls = pulls - v_head;
    const float t_pull_mid_us =
        static_cast<float>(rem_pulls) * h * a_bytes /
        (prof.b_in_mid_gbps * 1000.0f);
    if (t_pull_mid_us <= 0.5f * t_comp_us) {
      active_pull_warps = prof.dispatch_warps_mid;
    }
  }
  if (active_pull_warps == full_warps && !has_override(knobs, kOverrideVHead)) {
    v_head = 0u;
  }

  uint32_t active_rw = rw;
  if (rw > 0u &&
      t_comp_us > 0.0f && prof.b_hbm_gbps > 0.0f && prof.b_copy_gbps > 0.0f) {
    const float hbm_util = v_mem_bytes / (t_comp_us * 1000.0f * prof.b_hbm_gbps);
    const float tail_copy_us =
        static_cast<float>(total) * h * out_bytes * 2.0f /
        (prof.b_copy_gbps * 1000.0f);
    active_rw = (hbm_util < 0.85f && tail_copy_us >= prof.l_flag_us) ? rw : 0u;
  }

  d.selected_r_mask = encode_r_mask(active_pull_warps, comp_units, groups, false);
  d.selected_v_head = v_head;
  d.active_reduce_warps = active_rw;
  return d;
}

WEAVE_HOST_DEVICE PolicyDecision cta0_select_policy(
    HardwareArch arch,
    const WorkloadSpec& wl,
    const WeaveKnobs& knobs,
    const uint32_t* m_e,
    uint32_t dedup_pulls,
    uint32_t scatter_count = 0u) {
  (void)scatter_count;
  const MeasuredProfile prof = get_measured_profile(
      0u, knobs.block_m_l1, resolve_dispatch_warps(knobs, 4u));
  return cta0_select_policy(arch, prof, wl, knobs, m_e, dedup_pulls);
}

}  // namespace weave
