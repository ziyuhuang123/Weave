#pragma once

#include <deep_gemm/scheduler/weave_knobs_defs.cuh>

// Internal (retired from the public surface):
// 0 = SM 0 communication warps pull like every other SM; 1 = they become the
// dedicated streaming scheduler lane and the remaining SMs own the pull.
#ifndef WEAVE_SM0_STREAM_SCHED
#define WEAVE_SM0_STREAM_SCHED 0u
#endif
// MI308X per-CU 8-wave split between (comm_waves - compute_waves):
//   0 = auto (cost-model / workload selection),
//   1 = 0-8  (0 comm + 8 compute waves),
//   2 = 4-4  (4 comm + 4 compute waves, intra-CU overlap),
//   3 = 8-0  (8 comm + 0 compute waves on dedicated communication CUs).
#ifndef WEAVE_CU_WAVE_SPLIT
#define WEAVE_CU_WAVE_SPLIT 0u
#endif
#if WEAVE_CU_WAVE_SPLIT > 3
#error "WEAVE_CU_WAVE_SPLIT must be 0 (auto), 1 (0-8), 2 (4-4), or 3 (8-0)"
#endif
// Legacy internal compatibility threshold for auto mode on MI308X.
#ifndef WEAVE_AMD_8WAVE_MIN_TOK
#define WEAVE_AMD_8WAVE_MIN_TOK WEAVE_DUALGROUP_MIN_TOKENS
#endif
// 0 = every SM runs the dispatch pull; D = only D SMs pull remote tokens and
// the remaining SMs start GEMM work immediately.
#ifndef WEAVE_DISPATCH_ACTIVE_SMS
#define WEAVE_DISPATCH_ACTIVE_SMS 0u
#endif
// Dedicated fine-grained streaming Reduce warps carved out of the CTA
// communication warp group during Middle (0 = off; 1, 2, 4, 8 warps).
// Cost model: 0 stays bit-identical to Paper Eq. (1)-(3).  With N > 0 the lanes
// overlap the Combine reduction with T_mid on the spare Middle HBM bandwidth
// max(0, B_hbm - V_mem / (T_comp * 1000)), shrinking T_tail_reduce, while a
// CommQueueAsync middle scatter is drained by max(1, N_c - N) comm units.
#ifndef WEAVE_REDUCE_WARPS
#define WEAVE_REDUCE_WARPS 0u
#endif
#if WEAVE_REDUCE_WARPS != 0 && WEAVE_REDUCE_WARPS != 1 && WEAVE_REDUCE_WARPS != 2 && \
    WEAVE_REDUCE_WARPS != 4 && WEAVE_REDUCE_WARPS != 8
#error "WEAVE_REDUCE_WARPS must be 0 (off), 1, 2, 4 or 8"
#endif

// 0 = one global barrier before combine; G = chunked dedup combine sync: one
// cross-GPU release per (source rank, G-token chunk) once every deduplicated
// row of the chunk has been sent.  Requires local scatter dedup.
#ifndef WEAVE_COMBINE_SYNC_CHUNK
#define WEAVE_COMBINE_SYNC_CHUNK 0u
#endif
#if WEAVE_COMBINE_SYNC_CHUNK != 0 && WEAVE_COMBINE_SYNC_CHUNK != 16 && \
    WEAVE_COMBINE_SYNC_CHUNK != 32 && WEAVE_COMBINE_SYNC_CHUNK != 64 && \
    WEAVE_COMBINE_SYNC_CHUNK != 128 && WEAVE_COMBINE_SYNC_CHUNK != 512 && \
    WEAVE_COMBINE_SYNC_CHUNK != 896 && WEAVE_COMBINE_SYNC_CHUNK != 1024 && \
    WEAVE_COMBINE_SYNC_CHUNK != 2048 && WEAVE_COMBINE_SYNC_CHUNK != 4096
#error "WEAVE_COMBINE_SYNC_CHUNK must be 0, 16, 32, 64, 128, 512, 896, 1024, 2048 or 4096"
#endif
// Epilogue TMEM -> register pipeline: 0 = auto (2 stages at BM in {80, 96} or
// BM >= 240 with TMEM depth >= 1.75, else 1); 1..4 = explicit register stages,
// prefetching up to N-1 upcoming store blocks while converting block s.
#ifndef WEAVE_EPI_REG_STAGES
#define WEAVE_EPI_REG_STAGES 0u
#endif
#if WEAVE_EPI_REG_STAGES > 4
#error "WEAVE_EPI_REG_STAGES must be 0 (auto) or 1..4"
#endif
// L2-to-L1 interleaved scheduling ratio (1..4).
#ifndef WEAVE_SCHED_L2_RATIO
#define WEAVE_SCHED_L2_RATIO 1u
#endif
#if WEAVE_SCHED_L2_RATIO < 1 || WEAVE_SCHED_L2_RATIO > 4
#error "WEAVE_SCHED_L2_RATIO must be in [1, 4]"
#endif
// Register budget rebalance on SM103 (0 = 96/72/168, 1 = 64/56/192 at E/rank > 64).
#ifndef WEAVE_REG_BALANCE
#define WEAVE_REG_BALANCE 0u
#endif
#if WEAVE_REG_BALANCE > 1
#error "WEAVE_REG_BALANCE must be 0 or 1"
#endif

// --- Implementation --------------------------------------------------------
// 0 = fixed per-expert BM; 1 = per-expert dynamic BM ladder.
#ifndef WEAVE_ADAPT_BM
#define WEAVE_ADAPT_BM 0u
#endif
// Two-Level online tier requests (also consumed by the backend JIT defines).
// 0 = auto publication group; the CTA-0 OnlineRoutingPolicy adapts 1/2/4/8.
#ifndef WEAVE_READY_GROUP_SIZE
#define WEAVE_READY_GROUP_SIZE 0u
#endif
// Structural dedup executor code emitted by the JIT (0 = off, 2 = pull dedup
// + local fanout).  The CTA-0 ABI maps any non-zero code to the binary on pin.
#ifndef WEAVE_DEDUP_MODE
#define WEAVE_DEDUP_MODE 0u
#endif
// 0 = auto; per-GEMM per-expert block-M envelopes.
#ifndef WEAVE_BLOCK_M_L1
#define WEAVE_BLOCK_M_L1 0u
#endif
#ifndef WEAVE_BLOCK_M_L2
#define WEAVE_BLOCK_M_L2 0u
#endif
// 0 = auto; asymmetric epilogue store heights for GEMM1 and GEMM2.
#ifndef WEAVE_STORE_BLOCK_M_L1
#define WEAVE_STORE_BLOCK_M_L1 0u
#endif
#ifndef WEAVE_STORE_BLOCK_M_L2
#define WEAVE_STORE_BLOCK_M_L2 0u
#endif
// Historical primary spelling: WEAVE_STORE_BLOCK_M now aliases the GEMM1
// store height so existing launch scripts keep working.
#ifndef WEAVE_STORE_BLOCK_M
#define WEAVE_STORE_BLOCK_M WEAVE_STORE_BLOCK_M_L1
#endif
// 0 = full-precision local accumulation; 1 = hardware bf16x2 L2 atomic dedup
// before the NVLink/xGMI send.
#ifndef WEAVE_LOCAL_SCATTER_DEDUP
#define WEAVE_LOCAL_SCATTER_DEDUP 0u
#endif
// Scatter staging path:
//   0 = reg:  multi-stage register-direct scatter;
//   1 = smem: per-SM shared-memory scatter streamed by comm warps;
//   2 = hbm:  on-device HBM scatter buffer accumulating duplicate local hits.
#ifndef WEAVE_SCATTER_STAGING
#define WEAVE_SCATTER_STAGING 0u
#endif
#if WEAVE_SCATTER_STAGING > 2
#error "WEAVE_SCATTER_STAGING must be 0 (reg), 1 (smem) or 2 (hbm)"
#endif
#if WEAVE_SCATTER_STAGING != 0 && WEAVE_SCATTER_OWNER == 0
#error "smem / hbm scatter staging requires WEAVE_SCATTER_OWNER=1 (comm_only)"
#endif

namespace weave {

enum class HardwareArch : uint32_t {
  B300_SM100 = 0,
  H20_SM90 = 1,
  MI308X_GFX942 = 2,
};

// Unified B300 precision knob.  The same enum is mirrored by mma_type in
// deep_gemm.mega.weave_mega_moe and by csrc/apis/mega_moe.hpp.
enum class PrecisionMode : uint32_t {
  FP8xFP4 = 0,
  NVFP4 = 1,
  FP8xFP8 = 2,
  BF16 = 3,
};

WEAVE_HOST_DEVICE constexpr const char* precision_mode_name(
    PrecisionMode mode) {
  return mode == PrecisionMode::FP8xFP4 ? "fp8xfp4" :
         mode == PrecisionMode::NVFP4 ? "fp4xfp4" :
         mode == PrecisionMode::FP8xFP8 ? "fp8" : "bf16";
}

enum class ScatterPath : uint32_t {
  EpilogueInline = 0,
  CommQueueAsync = 1,
  LocalDedupFirst = 2,
};

enum OverrideBit : uint32_t {
  kOverrideSpatial = 1u << 0,
  kOverrideScatter = 1u << 1,
  kOverrideVHead = 1u << 2,
  kOverrideTemporal = 1u << 3,
};

static constexpr uint32_t kAutoU32 = 0xffffffffu;

// Upper bound of the WEAVE_REDUCE_WARPS lane count (mirrors the macro guard).
static constexpr uint32_t kMaxReduceWarps = 8u;

WEAVE_HOST_DEVICE constexpr uint32_t encode_r_mask(
    uint32_t comm_units, uint32_t comp_units, uint32_t groups,
    bool heterogeneous = false) {
  return ((comm_units & 0xffu) |
          ((comp_units & 0xffu) << 8u) |
          ((groups & 0xffu) << 16u) |
          (heterogeneous ? 0x80000000u : 0u));
}

WEAVE_HOST_DEVICE constexpr uint32_t r_comm_units(uint32_t r_mask) {
  return r_mask & 0xffu;
}
WEAVE_HOST_DEVICE constexpr uint32_t r_comp_units(uint32_t r_mask) {
  return (r_mask >> 8u) & 0xffu;
}
WEAVE_HOST_DEVICE constexpr uint32_t r_groups(uint32_t r_mask) {
  return (r_mask >> 16u) & 0xffu;
}
WEAVE_HOST_DEVICE constexpr bool r_heterogeneous(uint32_t r_mask) {
  return (r_mask & 0x80000000u) != 0u;
}

struct WeaveKnobs {
  // --- CTA-0 policy ABI: every field below is read by weave_cost_model.cuh.
  uint32_t enable_runtime_cost_model;
  uint32_t override_mask;
  uint32_t override_r_mask;
  uint32_t override_scatter_mode;
  uint32_t override_v_head;
  uint32_t block_m_fixed;   // Spatial fallback when the override r_mask is bad.
  uint32_t precision_mode;  // Implementation: numeric precision and MMA family.

  // --- Spatial -------------------------------------------------------------
  uint32_t dispatch_warps;      // 0 = auto; 4 or 8 warps per CTA.
  uint32_t scatter_active_sms;  // 0 = auto/all; K = throttled scatter SMs.
  uint32_t locality_domains;    // internal compatibility field.
  uint32_t sm0_stream_sched;    // internal compatibility field.
  uint32_t cu_wave_split;       // MI308X CU wave split: 0=auto, 1=0-8, 2=4-4, 3=8-0.
  uint32_t amd_8wave_min_tok;   // internal auto fallback floor in tokens.
  uint32_t dispatch_active_sms; // 0 = all; D = only D SMs run dispatch pull.
  uint32_t scatter_owner;       // 0 = epilogue_only; 1 = comm_only.
  uint32_t reduce_warps;        // 0 = off; 1..8 dedicated Middle Reduce warps.

  // --- Temporal ------------------------------------------------------------
  uint32_t l2_kblock_dep;       // 0/1: tight 1 L2 <-> 1 L1 wave schedule.
  uint32_t ring_blocks;         // 0 = auto live-pool ring; N = forced blocks.
  uint32_t early_stream_reduce; // 0/1: barrier-free per-token early reduce.
  uint32_t tmem_pipeline_mode;  // 0 auto; 100, 175, 200 permille stages.
  uint32_t head_pull_chunk;     // 0 = one prefix; N = tokens per chunk.
  uint32_t combine_sync_chunk;  // 0 = global barrier; G = chunked dedup sync.
  uint32_t epi_reg_stages;      // 0 = auto; 1 or 2 register stages.
  uint32_t sched_l2_ratio;      // 1..4: L2-to-L1 interleaved schedule ratio.

  // --- Implementation ------------------------------------------------------
  uint32_t adapt_bm;            // 0/1: per-expert dynamic BM ladder.
  uint32_t block_m_l1;          // 0 = auto; GEMM1 per-expert BM envelope.
  uint32_t block_m_l2;          // 0 = auto; GEMM2 per-expert BM envelope.
  uint32_t store_block_m_l1;    // 0 = auto; GEMM1 epilogue store height.
  uint32_t store_block_m_l2;    // 0 = auto; GEMM2 epilogue store height.
  uint32_t local_scatter_dedup; // 0/1: bf16x2 L2 atomic dedup before send.
  uint32_t scatter_staging;     // 0 = reg_2stage; 1 = smem; 2 = hbm_dedup.
  uint32_t reg_balance;         // 0/1: SM103 register rebalance (64/56/192).

  // --- Two-Level online tier (Tier 3) --------------------------------------
  // The public WEAVE_READY_GROUP_SIZE / WEAVE_DEDUP_MODE requests are also
  // read by the CTA-0 OnlineRoutingPolicy: an explicit value overrides the
  // routing-adaptive recommendation, kAutoU32 (dedup) / 0 (ready group) means
  // auto.  The backend JIT define blocks keep consuming the env directly for
  // the compile-time structure; these fields carry the same request to CTA-0.
  uint32_t ready_group_size;    // 0 = auto; 1/2/4/8 publication group.
  uint32_t dedup_mode;          // kAutoU32 = auto; 0 = off; 1 = on.
};
WEAVE_HOST_DEVICE constexpr uint32_t default_r_mask_for_arch(
    HardwareArch arch) {
  return arch == HardwareArch::B300_SM100
      ? encode_r_mask(4u, 8u, 4u, false)
      : (arch == HardwareArch::H20_SM90
             ? encode_r_mask(2u, 16u, 5u, false)
             : encode_r_mask(0u, 8u, 8u, false));
}

WEAVE_HOST_DEVICE constexpr WeaveKnobs default_weave_knobs(
    HardwareArch arch,
    PrecisionMode precision =
        static_cast<PrecisionMode>(WEAVE_PRECISION_MODE)) {
  // Presets 1/2/3 correspond to the -S, -S-T and -S-T-C ablations: the
  // runtime spatial search is disabled and a fixed per-architecture spatial
  // candidate is used.  Preset 0 enables the full CTA-0 cost model.
  const bool has_v_head_override =
      (WEAVE_V_HEAD != 0u && WEAVE_V_HEAD != kAutoU32);
  const uint32_t ablation_override_mask =
      ((WEAVE_ABLATION_PRESET == 0) ? 0u : 3u) |
      (has_v_head_override ? static_cast<uint32_t>(kOverrideVHead) : 0u);
  const uint32_t ablation_r_mask =
      (WEAVE_ABLATION_PRESET == 0) ? kAutoU32 : default_r_mask_for_arch(arch);
  const uint32_t ablation_scatter =
      (WEAVE_ABLATION_PRESET == 0) ? kAutoU32 : WEAVE_SCATTER_MODE;
  const uint32_t compiled_v_head =
      has_v_head_override ? static_cast<uint32_t>(WEAVE_V_HEAD) : kAutoU32;
  return WeaveKnobs{
      WEAVE_ENABLE_COST_MODEL,
      ablation_override_mask, ablation_r_mask, ablation_scatter, compiled_v_head,
      64u,
      static_cast<uint32_t>(precision),
      WEAVE_DISPATCH_WARPS,
      WEAVE_SCATTER_ACTIVE_SMS,
      WEAVE_LOCALITY_DOMAINS,
      WEAVE_SM0_STREAM_SCHED,
      WEAVE_CU_WAVE_SPLIT,
      WEAVE_AMD_8WAVE_MIN_TOK,
      WEAVE_DISPATCH_ACTIVE_SMS,
      WEAVE_SCATTER_OWNER,
      WEAVE_REDUCE_WARPS,
      WEAVE_L2_KBLOCK_DEP,
      WEAVE_RING_BLOCKS,
      WEAVE_EARLY_STREAM_REDUCE,
      WEAVE_TMEM_PIPELINE_MODE,
      WEAVE_HEAD_PULL_CHUNK,
      WEAVE_COMBINE_SYNC_CHUNK,
      WEAVE_EPI_REG_STAGES,
      WEAVE_SCHED_L2_RATIO,
      WEAVE_ADAPT_BM,
      WEAVE_BLOCK_M_L1,
      WEAVE_BLOCK_M_L2,
      WEAVE_STORE_BLOCK_M_L1,
      WEAVE_STORE_BLOCK_M_L2,
      WEAVE_LOCAL_SCATTER_DEDUP,
      WEAVE_SCATTER_STAGING,
      WEAVE_REG_BALANCE,
      WEAVE_READY_GROUP_SIZE,
      (WEAVE_DEDUP_MODE != 0u) ? 1u : 0u,
  };
}

// ---------------------------------------------------------------------------
// Host-side resolvers.  A zero value means "auto" and resolves to the
// architecture-specific default; a non-zero value is a validated override.
// ---------------------------------------------------------------------------
WEAVE_HOST_DEVICE constexpr uint32_t resolve_dispatch_warps(
    const WeaveKnobs& knobs, uint32_t auto_warps) {
  return knobs.dispatch_warps == 0u ? auto_warps : knobs.dispatch_warps;
}
WEAVE_HOST_DEVICE constexpr uint32_t resolve_scatter_active_sms(
    const WeaveKnobs& knobs, uint32_t num_sms) {
  return (knobs.scatter_active_sms == 0u ||
          knobs.scatter_active_sms >= num_sms)
      ? num_sms : knobs.scatter_active_sms;
}
WEAVE_HOST_DEVICE constexpr uint32_t resolve_locality_domains(
    const WeaveKnobs& knobs, HardwareArch arch) {
  if (knobs.locality_domains != 0u) return knobs.locality_domains;
  return arch == HardwareArch::MI308X_GFX942 ? 4u :
         (arch == HardwareArch::B300_SM100 ? 2u : 1u);
}
WEAVE_HOST_DEVICE constexpr uint32_t resolve_amd_8wave_min_tok(
    const WeaveKnobs& knobs, uint32_t auto_tokens = WEAVE_DUALGROUP_MIN_TOKENS) {
  return knobs.amd_8wave_min_tok == 0u ? auto_tokens : knobs.amd_8wave_min_tok;
}
// Dedicated Middle Reduce warps.  0 = off (paper Eq. (1)-(3) untouched);
// 1..8 lanes are carved out of the CTA communication warp group.  Runtime
// values above the validated maximum are clamped instead of over-subscribing
// the group, so a stray knob can never invent bandwidth.
WEAVE_HOST_DEVICE constexpr uint32_t resolve_reduce_warps(
    const WeaveKnobs& knobs) {
  return knobs.reduce_warps > kMaxReduceWarps ? kMaxReduceWarps
                                              : knobs.reduce_warps;
}
WEAVE_HOST_DEVICE constexpr uint32_t resolve_ring_blocks(
    const WeaveKnobs& knobs, uint32_t auto_blocks) {
  return knobs.ring_blocks == 0u ? auto_blocks : knobs.ring_blocks;
}
WEAVE_HOST_DEVICE constexpr uint32_t resolve_tmem_pipeline_mode(
    const WeaveKnobs& knobs, uint32_t auto_mode) {
  return knobs.tmem_pipeline_mode == 0u ? auto_mode : knobs.tmem_pipeline_mode;
}
WEAVE_HOST_DEVICE constexpr uint32_t resolve_dispatch_active_sms(
    const WeaveKnobs& knobs, uint32_t num_sms) {
  return (knobs.dispatch_active_sms == 0u ||
          knobs.dispatch_active_sms >= num_sms)
      ? num_sms : knobs.dispatch_active_sms;
}
// Auto register pipeline: two stages where the verified SM103 register
// prefetch pays off (BM in {80, 96, 240, 256} with TMEM depth >= 1.75), else 1.
WEAVE_HOST_DEVICE constexpr uint32_t resolve_epi_reg_stages(
    const WeaveKnobs& knobs, uint32_t block_m, uint32_t tmem_mode) {
  return knobs.epi_reg_stages != 0u ? knobs.epi_reg_stages
      : (((block_m == 80u || block_m == 96u || block_m >= 240u) &&
          tmem_mode >= 175u) ? 2u : 1u);
}
WEAVE_HOST_DEVICE constexpr uint32_t resolve_block_m(
    const WeaveKnobs& knobs, uint32_t phase_l1, uint32_t phase_l2,
    uint32_t auto_block_m) {
  (void)knobs;  // BM envelopes are passed explicitly by the caller.
  const uint32_t requested = phase_l2 != 0u ? phase_l2 : phase_l1;
  return requested == 0u ? auto_block_m : requested;
}
WEAVE_HOST_DEVICE constexpr uint32_t resolve_store_block_m(
    const WeaveKnobs& knobs, uint32_t phase_l1, uint32_t phase_l2,
    uint32_t auto_l1, uint32_t auto_l2) {
  (void)knobs;    // Store heights are passed explicitly by the caller.
  (void)auto_l1;  // GEMM1 auto height is folded into auto_l2 by the caller.
  return phase_l2 != 0u ? phase_l2 : (phase_l1 != 0u ? phase_l1 : auto_l2);
}

WEAVE_HOST_DEVICE constexpr bool has_override(
    const WeaveKnobs& knobs, uint32_t bit) {
  return (knobs.override_mask & bit) != 0u;
}

WEAVE_HOST_DEVICE constexpr uint32_t effective_scatter_mode(
    const WeaveKnobs& knobs, uint32_t auto_mode) {
  return has_override(knobs, kOverrideScatter)
      ? knobs.override_scatter_mode
      : auto_mode;
}

WEAVE_HOST_DEVICE constexpr uint32_t effective_r_mask(
    const WeaveKnobs& knobs, uint32_t auto_mask) {
  return has_override(knobs, kOverrideSpatial)
      ? knobs.override_r_mask
      : auto_mask;
}

WEAVE_HOST_DEVICE constexpr uint32_t effective_v_head(
    const WeaveKnobs& knobs, uint32_t auto_v_head) {
  return has_override(knobs, kOverrideVHead)
      ? knobs.override_v_head
      : auto_v_head;
}

}  // namespace weave
