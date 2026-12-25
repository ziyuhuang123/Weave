// Single vendor-neutral pure-C++17 Cost Model core for Weave MegaMoE.
// Arithmetic preserves weave_moe/costmodel/model.py operation order; compile with
// -ffp-contract=off for binary64 parity against the golden fixture.
#pragma once

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

// This header works standalone or after csrc/nv/utils/exception.hpp.  It never
// defines DG_HOST_ASSERT and always reports invalid input with a catchable error.
#ifndef WEAVE_COST_ASSERT
#define WEAVE_COST_ASSERT(cond) \
    do { \
        if (!(cond)) { \
            throw std::runtime_error(std::string("weave cost core assertion (") \
                                     + __FILE__ + ":" + std::to_string(__LINE__) \
                                     + "): " + #cond); \
        } \
    } while (0)
#endif

static constexpr int kCoeffStride = 19;
static constexpr int kMetaStride = 5;
static constexpr int32_t kFlagAdaptivePlan  = 1 << 0;
static constexpr int32_t kFlagAdaptiveSub64 = 1 << 1;
static constexpr int32_t kFlagGemm2Separate = 1 << 2;
static constexpr int32_t kFlagCommMeanRows  = 1 << 3;
static constexpr int32_t kFlagIsDefault     = 1 << 4;

#include "routing_cost_legacy.hpp"
#include "routing_cost_hw_eval.hpp"
#include "routing_cost_sb_eval.hpp"

// Public Rows entry points enforce the strict 18+n_bm Rows ABI.  Only the compact
// helper accepts the internal 8+n_bm vector representation.
[[maybe_unused]]
static std::tuple<int, double, double> select_variant_core(
        const int64_t* feat_rows, int world, int row_stride, int n_bm,
        const double* params, const int32_t* meta, int num_variants,
        int default_idx, int default_block_m, double min_gain) {
    return select_variant_core_impl(
        feat_rows, world, row_stride, n_bm, params, meta, num_variants,
        default_idx, default_block_m, min_gain);
}

[[maybe_unused]]
static std::tuple<int, double, double> select_hwmodel_compact_core(
        const int64_t* feat_rows, int world, int row_stride, int n_bm,
        const double* params, const int32_t* meta, const double* adtab,
        const int32_t* bms, int num_variants, int default_idx,
        int default_block_m, double guard_residual,
        const int64_t* hists = nullptr, int hist_epr = 0) {
    WEAVE_COST_ASSERT(num_variants > 0 and world > 0 and n_bm >= 0);
    weave_assert_packed_meta(meta, world, n_bm);
    WEAVE_COST_ASSERT(row_stride == 8 + n_bm);
    const auto sel = select_hwmodel_impl<false>(
        feat_rows, world, row_stride, n_bm, params, meta, adtab, bms,
        num_variants, default_idx, default_block_m, guard_residual, hists, hist_epr);
    return std::make_tuple(sel.index, sel.us, sel.margin);
}

[[maybe_unused]]
static std::tuple<int, double, double> select_hwmodel_core(
        const int64_t* feat_rows, int world, int row_stride, int n_bm,
        const double* params, const int32_t* meta, const double* adtab,
        const int32_t* bms, int num_variants, int default_idx,
        int default_block_m, double guard_residual,
        const int64_t* hists = nullptr, int hist_epr = 0) {
    WEAVE_COST_ASSERT(num_variants > 0 and world > 0 and n_bm >= 0);
    weave_assert_packed_meta(meta, world, n_bm);
    weave_assert_strict_rows(row_stride, n_bm);
    const auto sel = select_hwmodel_impl<false>(
        feat_rows, world, row_stride, n_bm, params, meta, adtab, bms,
        num_variants, default_idx, default_block_m, guard_residual, hists, hist_epr);
    return std::make_tuple(sel.index, sel.us, sel.margin);
}

// =============================================================================
// Golden-parity and scalar convenience entry points.
static inline WeaveSelectionTerms weave_select_hw_terms(
        const int64_t* feat_rows, int world, int row_stride, int n_bm,
        const double* params, const int32_t* meta, const double* adtab,
        const int32_t* bms, int num_variants, int default_idx,
        int default_block_m, double guard_residual,
        const int64_t* hists = nullptr, int hist_epr = 0) {
    WEAVE_COST_ASSERT(num_variants > 0 and world > 0 and n_bm >= 0);
    weave_assert_packed_meta(meta, world, n_bm);
    weave_assert_strict_rows(row_stride, n_bm);
    return select_hwmodel_impl<true>(
        feat_rows, world, row_stride, n_bm, params, meta, adtab, bms,
        num_variants, default_idx, default_block_m, guard_residual, hists, hist_epr);
}

static inline double sb_rank_total(
        const double* p, const double* adtab, int ad_off, bool adaptive, bool owner_comm,
        double n_act, double rows, double K1, double K2,
        const double* tiers, const double* firsts, double hot,
        double u_in, double mean_rows, double r_in) {
    return weave_eval_sb_row_terms(p, adtab, ad_off, adaptive, owner_comm,
                                   n_act, rows, K1, K2, tiers, firsts, hot,
                                   u_in, mean_rows, r_in).T_rank;
}

[[maybe_unused]]
static std::tuple<int, double, double> select_sb_amd_core(
        const int64_t* feat_rows, int world, int row_stride, int n_bm,
        const double* params, const int32_t* meta, const double* adtab,
        int num_variants, int default_idx, int default_block_m,
        double guard_residual) {
    WEAVE_COST_ASSERT(num_variants > 0 and world > 0 and n_bm >= 0);
    weave_assert_packed_meta(meta, world, n_bm);
    weave_assert_strict_rows(row_stride, n_bm);
    const auto sel = select_sb_amd_impl<false>(
        feat_rows, world, row_stride, n_bm, params, meta, adtab,
        num_variants, default_idx, default_block_m, guard_residual);
    return std::make_tuple(sel.index, sel.us, sel.margin);
}

static inline WeaveSelectionTerms weave_select_sb_terms(
        const int64_t* feat_rows, int world, int row_stride, int n_bm,
        const double* params, const int32_t* meta, const double* adtab,
        int num_variants, int default_idx, int default_block_m,
        double guard_residual) {
    WEAVE_COST_ASSERT(num_variants > 0 and world > 0 and n_bm >= 0);
    weave_assert_packed_meta(meta, world, n_bm);
    weave_assert_strict_rows(row_stride, n_bm);
    return select_sb_amd_impl<true>(
        feat_rows, world, row_stride, n_bm, params, meta, adtab,
        num_variants, default_idx, default_block_m, guard_residual);
}
