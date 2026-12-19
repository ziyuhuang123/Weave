#pragma once

// ---------------------------------------------------------------------------
// weave-owned tuning layer for the v2 MegaMoE base.
//
// The upstream host snapshot (`csrc/v2/jit_kernels/`, `csrc/v2/apis/mega_moe_inference.hpp`)
// is kept verbatim, so weave's tuning is expressed through the offline hooks that
// upstream already reads (`DG_MEGA_MOE_TILES`, `DG_MEGA_MOE_SIMT_PULL`).  This
// header translates the public `WEAVE_V2_*` knobs into those hooks for the duration
// of one host call, and restores the previous environment afterwards.
//
// With every knob unset the tile translation is a no-op. Exactly one path defaults
// differently from upstream on NVFP4: the SIMT dispatch pull, for large per-rank token
// counts. It is output-bit-identical to upstream, so a size-gated default is safe (measured
// on B200, see docs/v2_advantages.md). `WEAVE_V2_SIMT_PULL=0` restores upstream's choice.
//
// The FP8 combine (`WEAVE_V2_FP8_COMBINE`) is opt-in ONLY and defaults to upstream's OFF.
// It is an upstream feature that quantizes the expert output to FP8 before the cross-card
// writeback and dequantizes on the receiver: it roughly halves the return traffic but the
// output is no longer bit-identical to upstream's BF16 combine. Because it changes the
// numeric format of the result, it must never be enabled by default or by the cost model;
// the caller opts in explicitly. It also changes the symmetric-buffer layout, so the
// translation runs at sizing and slicing as well as launch.
//
// Deduplication: upstream #174 (81651f7) made the SIMT dispatch pull the *default* on
// SM103 for NVFP4 with BLOCK_M <= 128, which is the same feature weave used to expose
// as an advantage on B300.  Upstream's copy is the one that runs; `WEAVE_V2_SIMT_PULL`
// is now only an override of it (and still an independent choice for fp8xfp4, which
// upstream leaves off on SM103).
// ---------------------------------------------------------------------------

#include <cstdlib>
#include <memory>
#include <optional>
#include <string>

#include <deep_jit/utils/env.hpp>

#include "../utils/exception.hpp"

namespace deep_gemm::v2::mega {

// One scoped environment assignment, restored on destruction.
class ScopedEnv {
public:
    ScopedEnv(const char* name, const std::string& value) : name_(name) {
        if (const char* previous = std::getenv(name)) {
            previous_ = previous;
            had_previous_ = true;
        }
        setenv(name, value.c_str(), 1);
    }

    ~ScopedEnv() {
        if (had_previous_)
            setenv(name_, previous_->c_str(), 1);
        else
            unsetenv(name_);
    }

    ScopedEnv(const ScopedEnv&) = delete;
    ScopedEnv& operator=(const ScopedEnv&) = delete;

private:
    const char* name_;
    bool had_previous_ = false;
    std::optional<std::string> previous_;
};

// `STORE_BLOCK_M` must divide `BLOCK_M / kNumEpilogueWarpgroups` and be a multiple
// of `ATOM_M` (8); see the static asserts in the v2 epilogue.  Upstream's mapping
// (<=16 -> 8, <=64 -> 16, <=128 -> 32, <=192 -> 48, else 24/40, with L2 pinned to 8 at
// BLOCK_M=240 for fp8xfp4) predates BLOCK_M=96 being walked, and yields 32 for it,
// which does not divide 48.  Keep upstream's value whenever it is legal and otherwise
// take the largest legal one, per axis.
static int weave_v2_legal_store_block_m(const int upstream, const int wg_block_m) {
    if (upstream % 8 == 0 and wg_block_m % upstream == 0)
        return upstream;
    for (int s = wg_block_m; s >= 8; s -= 8) {
        if (wg_block_m % s == 0)
            return s;
    }
    return 0;
}

static std::pair<int, int> weave_v2_store_block_m(const int block_m, const std::string& mma_type) {
    // Upstream branches on `mma_kind == MXFP8FP4`, which `parse_mma_kind` gives for both
    // "fp8xfp4" and "fp8xfp8"; matching only the first spelling sent fp8xfp8 down the
    // 40/40 arm at BLOCK_M=240 instead of upstream's 24/8.
    const bool mxfp8fp4 = mma_type == "fp8xfp4" or mma_type == "fp8xfp8";
    const int upstream_l1 = block_m <= 16 ? 8 : block_m <= 64 ? 16 : block_m <= 128 ? 32 :
                            block_m <= 192 ? 48 : (mxfp8fp4 ? 24 : 40);
    const int upstream_l2 = (block_m == 240 and mxfp8fp4) ? 8 : upstream_l1;
    const int wg_block_m = block_m / 2;
    return {weave_v2_legal_store_block_m(upstream_l1, wg_block_m),
            weave_v2_legal_store_block_m(upstream_l2, wg_block_m)};
}

// BLOCK_M candidates the v2 device snapshot accepts (`layout::kCandidateBlockM`).
static bool weave_v2_is_candidate_block_m(const int block_m) {
    for (const int candidate: {8, 16, 32, 64, 96, 128, 192, 240}) {
        if (candidate == block_m)
            return true;
    }
    return false;
}

// Scoped `WEAVE_V2_BLOCK_M` -> `DG_MEGA_MOE_TILES`.  A no-op when the knob is unset,
// so the default path never touches upstream's environment.
class WeaveV2TileOverride {
public:
    explicit WeaveV2TileOverride(const std::string& mma_type) {
        const int block_m = deep_jit::get_env<int>("WEAVE_V2_BLOCK_M", 0);
        if (block_m == 0)
            return;
        DG_HOST_ASSERT(weave_v2_is_candidate_block_m(block_m) and
                       "WEAVE_V2_BLOCK_M must be one of 8,16,32,64,96,128,192,240");
        const auto [store_block_m_l1, store_block_m_l2] = weave_v2_store_block_m(block_m, mma_type);
        DG_HOST_ASSERT(store_block_m_l1 > 0 and store_block_m_l2 > 0 and
                       "WEAVE_V2_BLOCK_M has no legal STORE_BLOCK_M with 2 epilogue warpgroups");
        // "cluster,block_m,store_block_m_l1,store_block_m_l2,block_k,epilogue_warpgroups";
        // block_k is in pre-scaling 8-bit units, so 128 reproduces upstream's per-dtype BLOCK_K.
        const auto tiles = "2," + std::to_string(block_m) + "," + std::to_string(store_block_m_l1) +
                           "," + std::to_string(store_block_m_l2) + ",128,2";
        env_ = std::make_unique<ScopedEnv>("DG_MEGA_MOE_TILES", tiles);
    }

private:
    std::unique_ptr<ScopedEnv> env_;
};

// The SIMT-pull default is size-gated because the register loads only beat TMA once enough
// tokens are in flight: measured on B200 against upstream dev it loses up to 1.7% at
// S <= 1024, is neutral at S = 2048 and wins from S = 4096 up. It changes no layout and is
// output-bit-identical, so it can gate on the actual per-rank token count. The gate is kept
// only on sizes proven not to regress (EP2 and EP4, six models, S in {16,128,1024,8192,16384});
// see docs/v2_advantages.md.
static constexpr int kSimtPullMinTokens = 1024;

// Scoped `WEAVE_V2_SIMT_PULL` -> `DG_MEGA_MOE_SIMT_PULL`.  The SIMT dispatch pull (one
// remote round trip per token, no SMEM send buffer) is upstream's feature; on dev it is
// the default on SM103 for NVFP4 with BLOCK_M <= 128 and on SM107 with packed FP4 weight
// stages.  unset = weave's size-gated NVFP4 default, 0 = force off, 1 = force on.
class WeaveV2SimtPullOverride {
public:
    WeaveV2SimtPullOverride(const std::string& mma_type, const int num_tokens) {
        const int mode = deep_jit::get_env<int>("WEAVE_V2_SIMT_PULL", -1);
        if (mode >= 0) {
            env_ = std::make_unique<ScopedEnv>("DG_MEGA_MOE_SIMT_PULL", mode != 0 ? "1" : "0");
            return;
        }
        if (mma_type != "nvfp4xnvfp4" or num_tokens < kSimtPullMinTokens or
            deep_jit::get_env<int>("DG_MEGA_MOE_SIMT_PULL", -1) >= 0)
            return;
        env_ = std::make_unique<ScopedEnv>("DG_MEGA_MOE_SIMT_PULL", "1");
    }

private:
    std::unique_ptr<ScopedEnv> env_;
};

// Scoped `WEAVE_V2_FP8_COMBINE` -> `DG_USE_FP8_COMBINE`. Upstream implements the FP8 combine
// (8 bytes per lane instead of 16, one UE8M0 scale per 128 columns, dequantized by the
// receiver) but leaves it off, and weave keeps that default: unset is a no-op. This is a
// public opt-in, never a default and never chosen by the cost model, because it changes the
// output numeric format (BF16 -> FP8 quantized -> summed), so the result is no longer
// bit-identical to upstream. `WEAVE_V2_FP8_COMBINE=1` enables it, `=0` forces upstream's BF16
// path; an explicit `DG_USE_FP8_COMBINE` is honoured by upstream directly. It halves the
// combine region of the symmetric buffer, so this translation must run at sizing and slicing
// as well as launch, and every rank must agree on it (the buffer rendezvous enforces equal
// sizes across ranks).
class WeaveV2Fp8CombineOverride {
public:
    WeaveV2Fp8CombineOverride() {
        const int mode = deep_jit::get_env<int>("WEAVE_V2_FP8_COMBINE", -1);
        if (mode >= 0)
            env_ = std::make_unique<ScopedEnv>("DG_USE_FP8_COMBINE", mode != 0 ? "1" : "0");
    }

private:
    std::unique_ptr<ScopedEnv> env_;
};

// All translations, applied together at every v2 host entry point. `num_tokens` is the
// actual per-rank token count, or -1 where it is unknown (sizing, block_m); it gates the
// SIMT pull only, which changes no layout.
struct WeaveV2Knobs {
    WeaveV2Knobs(const std::string& mma_type, const int num_tokens = -1)
        : tiles(mma_type), simt_pull(mma_type, num_tokens), fp8_combine() {}
    WeaveV2TileOverride tiles;
    WeaveV2SimtPullOverride simt_pull;
    WeaveV2Fp8CombineOverride fp8_combine;
};

}  // namespace deep_gemm::v2::mega
