// Generated CDNA3 stage-1 GEMM body. Do not edit by hand.
// Stage1 CK alias block, PackedArgument layout, quantizer and tile runner are
// byte-identical excerpts from v956_stage1_512.pinned.cu. The only added code
// is a host/device interface constructor after the pinned pointer fields.
#pragma once
#include "gemm_moe_ck2stages_common_blockscale.cuh"
#include <array>
#include <cmath>
#include <cstdint>
#include <type_traits>
#include <hip/hip_runtime.h>

// ---- exact v956 lines 27-93: aliases and template parameters ----
// --- Exact template-parameter mirrors of the official generated bodies. ---
using V924A0 = F8;
using V924B0 = F8;
using V924Acc = F32;
using V924E = B16;
using V924CElementOp = MulABScaleExpertWeightA8W8blkscale;
struct V937StoreF32
{
    template <typename E, typename C, typename D2>
    __host__ __device__ constexpr void operator()(E& e, const C& c, const D2&) const
    {
        e = ck::type_convert<F32>(c);
    }
};
using V924A1 = F32;
using V924B1 = F32;
using V924Ds = ck::Tuple<F32>;
using V924DsLayout = ck::Tuple<Row>;
using V924Pass = ck::tensor_operation::element_wise::PassThrough;
constexpr auto V924GemmSpec = ck::tensor_operation::device::GemmSpecialization::Default;
constexpr ck::index_t V924ScaleBlockM = 1;
constexpr ck::index_t V924ScaleBlockN = 128;
constexpr ck::index_t V924ScaleBlockK = 128;

// stage1: M64 x N128 x K128, 512 threads, MWaves=1, NWaves=8,
// MXdlPerWave=4, NXdlPerWave=1, V3, SiLU, blockscale, NSwizzle=false.
using V924Stage1M64Op = ck::tensor_operation::device::DeviceMoeGemmBlockScale<
    Row, Col, V924DsLayout, Row,
    V924A0, V924A1, V924B0, V924B1, V924Ds, F32, V924Acc, F32,
    V924Pass, V924Pass, V937StoreF32, V924GemmSpec,
    512, V924ScaleBlockM, V924ScaleBlockN, V924ScaleBlockK,
    64, 128, 128,
    16, 16,
    16, 16,
    4, 1,
    ck::Sequence<8, 64, 1>, ck::Sequence<1, 0, 2>, ck::Sequence<1, 0, 2>, 2, 16, 16, false,
    ck::Sequence<8, 64, 1>, ck::Sequence<1, 0, 2>, ck::Sequence<1, 0, 2>, 2, 16, 16, false,
    4, 1, ck::Sequence<1, 32, 1, 16>, ck::Sequence<2, 1, 1, 1>,
    ck::BlockGemmPipelineScheduler::Intrawave,
    ck::BlockGemmPipelineVersion::v3,
    1, false, true, false, false, int32_t, V924A0, V924A0, V924A0, V924A0, false>;

// stage2: M64 x N256 x K128, 512 threads, MWaves=1, NWaves=8,
// MXdlPerWave=4, NXdlPerWave=2, V1, blockscale, NSwizzle=false.
using V924Stage2Op = ck::tensor_operation::device::DeviceMoeGemmBlockScale<
    Row, Col, V924DsLayout, Row,
    V924A0, V924A1, V924B0, V924B1, V924Ds, V924E, V924Acc, F32,
    V924Pass, V924Pass, V924CElementOp, V924GemmSpec,
    512, V924ScaleBlockM, V924ScaleBlockN, V924ScaleBlockK,
    64, 256, 128,
    16, 16,
    16, 16,
    4, 2,
    ck::Sequence<8, 64, 1>, ck::Sequence<1, 0, 2>, ck::Sequence<1, 0, 2>, 2, 16, 16, false,
    ck::Sequence<8, 64, 1>, ck::Sequence<1, 0, 2>, ck::Sequence<1, 0, 2>, 2, 16, 16, false,
    4, 2, ck::Sequence<1, 8, 1, 64>, ck::Sequence<2, 1, 1, 1>,
    ck::BlockGemmPipelineScheduler::Intrawave,
    ck::BlockGemmPipelineVersion::v1,
    0, false, false, false, false, int32_t, V924A0, V924A0, V924A0, V924A0, false>;


// v1098 runtime-M stage1 inventory.  These are the same official
// DeviceMoeGemmBlockScale template layers used by v956, retained at the OV1
// 512-thread carrier so a single code object can select the M tile at runtime.
// M64 is the accepted v956 body byte-for-byte.  M32 and M128 use the official
// stage1 parameter shapes with MWaves/NWaves adjusted to occupy all eight waves.
using V1098Stage1M32Op = ck::tensor_operation::device::DeviceMoeGemmBlockScale<
    Row, Col, V924DsLayout, Row,
    V924A0, V924A1, V924B0, V924B1, V924Ds, F32, V924Acc, F32,
    V924Pass, V924Pass, V937StoreF32, V924GemmSpec,
    512, V924ScaleBlockM, V924ScaleBlockN, V924ScaleBlockK,
    32, 128, 128,
    16, 16,
    16, 16,
    2, 2,
    ck::Sequence<8, 32, 1>, ck::Sequence<1, 0, 2>, ck::Sequence<1, 0, 2>, 2, 16, 16, false,
    ck::Sequence<8, 32, 1>, ck::Sequence<1, 0, 2>, ck::Sequence<1, 0, 2>, 2, 16, 16, false,
    2, 2, ck::Sequence<1, 16, 1, 16>, ck::Sequence<2, 1, 1, 1>,
    ck::BlockGemmPipelineScheduler::Intrawave,
    ck::BlockGemmPipelineVersion::v1,
    1, false, true, false, false, int32_t, V924A0, V924A0, V924A0, V924A0, false>;

using V924Grid1 = typename V924Stage1M64Op::GridwiseGemm64;
using V924Grid2 = typename V924Stage2Op::GridwiseGemm64;
using V1098Grid1M32 = typename V1098Stage1M32Op::GridwiseGemm64;

struct V1098Stage1M32 {
  static constexpr unsigned MPerBlock = 32;
  static constexpr unsigned PhysicalMPerBlock = 32;
  static constexpr bool Uses2Lds = false;
  static constexpr unsigned SecondLdsOffset = 0;
  static constexpr unsigned SecondLdsSpan = 0;
  using Grid = V1098Grid1M32;
};
struct V1098Stage1M64 {
  static constexpr unsigned MPerBlock = 64;
  static constexpr unsigned PhysicalMPerBlock = 64;
  static constexpr bool Uses2Lds = true;
  static constexpr unsigned SecondLdsOffset = 32768;
  static constexpr unsigned SecondLdsSpan = 32768;
  using Grid = V924Grid1;
};
static_assert(V924Grid1::MaxBlockSize == 512);
static_assert(V1098Grid1M32::MaxBlockSize == 512);
static_assert(V924Grid2::MaxBlockSize == 512);
static_assert(V924Stage1M64Op::NXdlPerWave64 == 1);
static_assert(V1098Stage1M32Op::NXdlPerWave64 == 1);
static_assert(V924Stage2Op::NXdlPerWave64 == 2);

// ---- exact v956 lines 102-150 plus interface constructor ----
namespace v927_fused {
template <typename Gridwise>
struct PackedArgument : public Gridwise::Problem {
    using OriginalArgument = typename Gridwise::Argument;
    using Problem = typename Gridwise::Problem;
    using SortedTokenIds = decltype(std::declval<OriginalArgument>().p_sorted_token_ids);
    using SortedExpertIds = decltype(std::declval<OriginalArgument>().p_sorted_expert_ids);
    using MaxTokenId = decltype(std::declval<OriginalArgument>().p_max_token_id);
    using AGrid = decltype(std::declval<OriginalArgument>().p_a_grid);
    using BGrid = decltype(std::declval<OriginalArgument>().p_b_grid);
    using DsGrid = decltype(std::declval<OriginalArgument>().p_ds_grid);
    using CGrid = decltype(std::declval<OriginalArgument>().p_c_grid);
    using AScaleGrid = decltype(std::declval<OriginalArgument>().p_a_scale_grid);
    using BScaleGrid = decltype(std::declval<OriginalArgument>().p_b_scale_grid);
    using AElementOp = decltype(std::declval<OriginalArgument>().a_element_op);
    using BElementOp = decltype(std::declval<OriginalArgument>().b_element_op);
    using CElementOp = decltype(std::declval<OriginalArgument>().c_element_op);

    __host__ __device__ PackedArgument(const PackedArgument&) = default;

    __host__ explicit PackedArgument(const OriginalArgument& argument)
        : Problem(static_cast<const Problem&>(argument)),
          p_sorted_token_ids{argument.p_sorted_token_ids},
          p_sorted_expert_ids{argument.p_sorted_expert_ids},
          p_max_token_id{argument.p_max_token_id},
          p_a_grid{argument.p_a_grid},
          p_b_grid{argument.p_b_grid},
          p_ds_grid{argument.p_ds_grid},
          p_c_grid{argument.p_c_grid},
          p_a_scale_grid{argument.p_a_scale_grid},
          p_b_scale_grid{argument.p_b_scale_grid},
          a_element_op{argument.a_element_op},
          b_element_op{argument.b_element_op},
          c_element_op{argument.c_element_op}
    {
    }

    SortedTokenIds p_sorted_token_ids;
    SortedExpertIds p_sorted_expert_ids;
    MaxTokenId p_max_token_id;
    AGrid p_a_grid;
    BGrid p_b_grid;
    DsGrid p_ds_grid;
    CGrid p_c_grid;
    AScaleGrid p_a_scale_grid;
    BScaleGrid p_b_scale_grid;
    AElementOp a_element_op;
    BElementOp b_element_op;
    CElementOp c_element_op;

    __host__ __device__ PackedArgument(
        SortedTokenIds sorted_token_ids_,
        SortedExpertIds sorted_expert_ids_,
        MaxTokenId max_token_id_,
        AGrid a_grid_,
        BGrid b_grid_,
        CGrid c_grid_,
        AScaleGrid a_scale_grid_,
        BScaleGrid b_scale_grid_,
        ck::index_t num_tokens_,
        ck::index_t topk_,
        ck::index_t sorted_rows_,
        ck::index_t n_,
        ck::index_t k_,
        ck::index_t stride_a_,
        ck::index_t stride_b_,
        ck::index_t stride_c_)
        : Problem(num_tokens_, topk_, sorted_rows_, n_, k_,
                  stride_a_, stride_b_, std::array<ck::index_t, 1>{0},
                  stride_c_, 1),
          p_sorted_token_ids{sorted_token_ids_},
          p_sorted_expert_ids{sorted_expert_ids_},
          p_max_token_id{max_token_id_},
          p_a_grid{a_grid_},
          p_b_grid{b_grid_},
          p_ds_grid{},
          p_c_grid{c_grid_},
          p_a_scale_grid{a_scale_grid_},
          p_b_scale_grid{b_scale_grid_},
          a_element_op{}, b_element_op{}, c_element_op{}
    {
    }
};

// ---- exact v956 lines 292-519: tile quantizer and runner ----
// 512 threads = 128 independent 1x128 route groups per CTA. The arithmetic
// order matches the Aiter v0.1.6 gfx942 per-group quantizer used by v85.
struct Quantizer128 {
    static constexpr unsigned int GroupsPerCTA = 128;
    static constexpr unsigned int SharedMemoryBytes = (512 + GroupsPerCTA) * sizeof(float);

    __device__ static void quantize_groups_1x128(
        const float* base_src,
        ck::f8_t* base_dst,
        float* base_scales,
        unsigned long long group_base,
        unsigned long long total_groups,
        const int* sorted_token_ids,
        int tokens,
        int topk,
        int groups_per_row,
        void* scratch)
    {
#if CK_TILE_USE_OCP_FP8
        static_assert(!CK_TILE_USE_OCP_FP8,
                      "gfx942 FNUZ quantizer selected for an OCP-FP8 build");
#endif
        auto* reduction = static_cast<float*>(scratch);
        const unsigned int tid = threadIdx.x;
        const unsigned int group_in_cta = tid / 4;
        const unsigned int group_lane = tid % 4;
        const unsigned long long logical_group = group_base + group_in_cta;
        const unsigned long long route = logical_group / groups_per_row;
        const int fused = logical_group < total_groups ? sorted_token_ids[route] : tokens;
        const int token = fused & 0xffffff;
        const int slot = static_cast<unsigned int>(fused) >> 24;
        const bool valid =
            logical_group < total_groups && token < tokens && slot < topk;
        const unsigned long long dense_group =
            (static_cast<unsigned long long>(token) * topk + slot) * groups_per_row +
            logical_group % groups_per_row;

        if(valid)
        {
            float local_abs_max = 1.0e-10f;
            const unsigned long long element_base =
                dense_group * 128ull + group_lane * 32ull;
#pragma unroll
            for(unsigned int i = 0; i < 32; ++i)
            {
                const float value = base_src[element_base + i];
                local_abs_max = fmaxf(local_abs_max, fabsf(value));
            }
            reduction[tid] = local_abs_max;
        }
        __syncthreads();

        if(valid && group_lane == 0)
        {
            float abs_max = 1.0e-10f;
#pragma unroll
            for(unsigned int lane = 0; lane < 4; ++lane)
                abs_max = fmaxf(abs_max, reduction[group_in_cta * 4 + lane]);
            const float inverse_dtype_max =
                1.0f / ck_tile::type_convert<float>(ck_tile::numeric<ck_tile::fp8_t>::max());
            const float scale = abs_max * inverse_dtype_max;
            reduction[512 + group_in_cta] = scale;
            base_scales[dense_group] = scale;
        }
        __syncthreads();

        if(valid)
        {
            const float inverse_scale = 1.0f / reduction[512 + group_in_cta];
            const unsigned long long element_base =
                dense_group * 128ull + group_lane * 32ull;
            auto* dst_bytes = reinterpret_cast<std::uint8_t*>(base_dst);
            const float fp8_max =
                ck_tile::type_convert<float>(ck_tile::numeric<ck_tile::fp8_t>::max());
#pragma unroll
            for(unsigned int i = 0; i < 32; i += 2)
            {
                using F32x2 = float __attribute__((ext_vector_type(2)));
                F32x2 input_pair{base_src[element_base + i],
                                  base_src[element_base + i + 1]};
                F32x2 inverse_pair{inverse_scale, inverse_scale};
                F32x2 scaled_pair;
                asm volatile("v_pk_mul_f32 %0, %1, %2"
                             : "=v"(scaled_pair)
                             : "v"(input_pair), "v"(inverse_pair));
                const float value0 =
                    __builtin_amdgcn_fmed3f(scaled_pair[0], fp8_max, -fp8_max);
                const float value1 =
                    __builtin_amdgcn_fmed3f(scaled_pair[1], fp8_max, -fp8_max);
                const std::uint16_t packed =
                    __builtin_amdgcn_cvt_pk_fp8_f32(value0, value1, 0, 0);
                dst_bytes[element_base + i] = static_cast<std::uint8_t>(packed & 0xffu);
                dst_bytes[element_base + i + 1] = static_cast<std::uint8_t>(packed >> 8);
            }
        }
    }
};

// v956: no CTA barrier inside the epilogue. Eight lanes own one dense token
// row and reduce its 128 values with an 8-lane shuffle. The source is indexed
// by dense token row because CK scatters C by token, and every lane executes
// the shuffle even for a padded route.
template <int MPerBlock, int NPerBlock>
__device__ __forceinline__ void quantize_c_tile_1x128(
    const float* base_src,
    ck::f8_t* base_dst,
    float* base_scales,
    const int* sorted_token_ids,
    int block_m,
    int block_n,
    int route_rows,
    int topk,
    int groups_per_row,
    int c_stride,
    void* scratch)
{
    static_assert(MPerBlock == 32 || MPerBlock == 64 || MPerBlock == 128,
                  "runtime-M stage1 supports 32/64/128");
    static_assert(NPerBlock == 128, "runtime-M stage1 expects N128");
    static_assert(512 % MPerBlock == 0 && MPerBlock <= 512,
                  "CTA must have an integer lane count per route row");
    (void)scratch;
    constexpr unsigned lanes_per_row = 512u / MPerBlock;
    constexpr unsigned elements_per_lane = NPerBlock / lanes_per_row;
    static_assert(lanes_per_row % 2u == 0u, "pair stores require even lanes per row");
    static_assert(lanes_per_row * elements_per_lane == NPerBlock,
                  "quantizer lane partition must cover N");
    const unsigned int tid = threadIdx.x;
    const unsigned int row = tid / lanes_per_row;
    const unsigned int lane = tid % lanes_per_row;
    static_assert(MPerBlock * (512u / MPerBlock) == 512u, "CTA partition changed");
    const int route = block_m * MPerBlock + static_cast<int>(row);
    const int fused = sorted_token_ids[route];
    const int token = fused & 0xffffff;
    const int slot = static_cast<unsigned int>(fused) >> 24;
    const bool valid = token < route_rows && slot < topk;
    const int dense_row = token * topk + slot;
    const int dense_group = dense_row * groups_per_row + block_n;
    const float* src = base_src +
                       static_cast<unsigned long long>(dense_row) * c_stride +
                       block_n * NPerBlock + lane * elements_per_lane;

    float abs_max = 1.0e-10f;
    if(valid)
    {
#pragma unroll
        for(unsigned int i = 0; i < elements_per_lane; ++i)
            abs_max = fmaxf(abs_max, fabsf(src[i]));
    }
    for(unsigned int delta = 1u; delta < lanes_per_row; delta <<= 1u)
        abs_max = fmaxf(abs_max,
                        __shfl_xor_sync(0xffffffffffffffffull, abs_max,
                                        static_cast<int>(delta),
                                        static_cast<int>(lanes_per_row)));

    const float inverse_dtype_max =
        1.0f / ck_tile::type_convert<float>(ck_tile::numeric<ck_tile::fp8_t>::max());
    const float scale = abs_max * inverse_dtype_max;
    if(valid && lane == 0)
        base_scales[dense_group] = scale;

    if(valid)
    {
        const float inverse_scale = 1.0f / scale;
        const float fp8_max =
            ck_tile::type_convert<float>(ck_tile::numeric<ck_tile::fp8_t>::max());
        auto* dst = reinterpret_cast<std::uint8_t*>(base_dst) +
                    static_cast<unsigned long long>(dense_group) * NPerBlock +
                    lane * elements_per_lane;
        auto store_pair = [&](float a, float b, unsigned int offset) {
            const float sa = __builtin_amdgcn_fmed3f(a * inverse_scale, fp8_max, -fp8_max);
            const float sb = __builtin_amdgcn_fmed3f(b * inverse_scale, fp8_max, -fp8_max);
            const std::uint16_t packed =
                __builtin_amdgcn_cvt_pk_fp8_f32(sa, sb, 0, 0);
            *reinterpret_cast<std::uint16_t*>(dst + offset) = packed;
        };
#pragma unroll
        for(unsigned int i = 0; i < elements_per_lane; i += 2)
            store_pair(src[i], src[i + 1], i);
    }
}

template <typename Gridwise,
          bool HasMainKBlockLoop,
          ck::InMemoryDataOperationEnum MemoryOp,
          ck::TailNumber Tail>
__device__ __forceinline__ void run_tiles_80_two_lds_tilequant(
    const PackedArgument<Gridwise>& arg,
    void* arena,
    ck::index_t cta_id,
    ck::f8_t* quant_output,
    float* quant_scales,
    int route_rows,
    int topk,
    int groups_per_row)
{
    auto* arena_bytes = static_cast<unsigned char*>(arena);
    void* shared0 = arena_bytes;
    void* shared1 = arena_bytes + 32768;
    const ck::index_t tile_count = arg.MBlock * arg.NBlock;
    for(ck::index_t tile = cta_id; tile < tile_count; tile += 80)
    {
        const ck::index_t tile_n = tile % arg.NBlock;
        const ck::index_t tile_m = tile / arg.NBlock;
        auto ds_grid_pointer = arg.p_ds_grid;
        Gridwise::template Run_2LdsAt<HasMainKBlockLoop, MemoryOp, Tail>(
            arg.p_sorted_token_ids,
            arg.p_sorted_expert_ids,
            arg.p_max_token_id,
            arg.p_a_grid,
            arg.p_b_grid,
            ds_grid_pointer,
            arg.p_c_grid,
            arg.p_a_scale_grid,
            arg.p_b_scale_grid,
            shared0,
            shared1,
            arg,
            arg.a_element_op,
            arg.b_element_op,
            arg.c_element_op,
            tile_n,
            tile_m);
        ck::block_sync_lds();
        __threadfence_block();
        __syncthreads();
        quantize_c_tile_1x128<64, 128>(
            reinterpret_cast<const float*>(arg.p_c_grid),
            quant_output,
            quant_scales,
            arg.p_sorted_token_ids,
            static_cast<int>(tile_m),
            static_cast<int>(tile_n),
            route_rows,
            topk,
            groups_per_row,
            static_cast<int>(arg.StrideC),
            static_cast<void*>(arena));
    }
}

} // namespace v927_fused
