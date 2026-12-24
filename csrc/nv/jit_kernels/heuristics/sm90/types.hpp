#pragma once

// SM90 uses register-resident WGMMA accumulators and FP8 weights with per-128
// float scale factors; it has no TMEM, FP4, cluster MMA, or TMA multicast.

struct MegaMoESM90Config {
    // Block tiling (no STORE_BLOCK_M / SF_BLOCK_M concept on SM90)
    int block_m, block_n, block_k;

    // Pool capacity, allocated SF capacity, and per-config logical SF stride.
    int num_max_pool_tokens;
    int num_padded_sf_pool_tokens, sf_pool_stride_tokens;

    int num_experts_per_wave;

    int num_sms;

    int num_stages, smem_size;

    // Thread layout: dispatch + non-epilogue (TMA) + epilogue (math)
    int num_dispatch_threads, num_non_epilogue_threads, num_epilogue_threads;

    // Scheduler and epilogue modes selected for this phase.
    bool direct_l2_scatter, nmajor_schedule, one_warp_cleanup, swap_ab;

    friend std::ostream& operator << (std::ostream& os, const MegaMoESM90Config& config) {
        os << "MegaMoESM90Config("
           << "block_m=" << config.block_m << ", block_n=" << config.block_n << ", block_k=" << config.block_k
           << ", num_max_pool_tokens=" << config.num_max_pool_tokens
           << ", num_padded_sf_pool_tokens=" << config.num_padded_sf_pool_tokens
           << ", sf_pool_stride_tokens=" << config.sf_pool_stride_tokens
           << ", num_experts_per_wave=" << config.num_experts_per_wave
           << ", num_sms=" << config.num_sms
           << ", num_stages=" << config.num_stages << ", smem_size=" << config.smem_size
           << ", num_dispatch_threads=" << config.num_dispatch_threads
           << ", num_non_epilogue_threads=" << config.num_non_epilogue_threads
           << ", num_epilogue_threads=" << config.num_epilogue_threads
           << ", direct_l2_scatter=" << config.direct_l2_scatter
           << ", nmajor_schedule=" << config.nmajor_schedule
           << ", one_warp_cleanup=" << config.one_warp_cleanup
           << ", swap_ab=" << config.swap_ab << ")";
        return os;
    }
};

enum class Sm90MoeHardwareProfile {
    LowSm,
    HighSm
};


struct Sm90MoeNumericalConfig {
    bool bf16_scaled_accum = false;
};

struct Sm90MoeLaunchConfig {
    MegaMoESM90Config l1;
    MegaMoESM90Config l2;
    Sm90MoeNumericalConfig numerical;
    bool fused_single_kernel = false;
};

static Sm90MoeHardwareProfile classify_sm90_moe_hardware(
    const int launch_num_sms) {
    DG_HOST_ASSERT(launch_num_sms > 0);
    return launch_num_sms < 100
        ? Sm90MoeHardwareProfile::LowSm
        : Sm90MoeHardwareProfile::HighSm;
}

enum class Sm90MoeShapeFamily {
    Generic,
    Compact,
    Wide
};

// Tokens-per-expert load, expressed in GLOBAL quantities (routed tokens over all
// ranks vs. all experts). Under uniform shares this is exactly the local ratio
// (local_tokens * topk / experts_per_rank), so the decision is unchanged there;
// under uneven shares it stays identical on every rank, which a local ratio cannot.
struct Sm90MoeLoad {
    int64_t routed_tokens;
    int64_t num_experts;

    bool valid() const {
        return routed_tokens >= 0 and num_experts > 0;
    }

    bool less_than(const int64_t value) const {
        return routed_tokens < value * num_experts;
    }

    bool less_equal(const int64_t value) const {
        return routed_tokens <= value * num_experts;
    }

    bool greater_than(const int64_t value) const {
        return routed_tokens > value * num_experts;
    }

    bool greater_equal(const int64_t value) const {
        return routed_tokens >= value * num_experts;
    }

    bool in_open_closed(const int64_t low, const int64_t high) const {
        return greater_than(low) and less_equal(high);
    }

    bool in_closed(const int64_t low, const int64_t high) const {
        return greater_equal(low) and less_equal(high);
    }
};

static Sm90MoeLoad get_sm90_moe_load(const Sm90MoeHeuristicInput& input) {
    const Sm90MoeLoad load {
        input.global_tokens() * input.num_topk,
        input.num_experts,
    };
    DG_HOST_ASSERT(load.valid());
    return load;
}
