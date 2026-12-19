// CORR-10 regression: workspace sizing must not wrap 32-bit intermediates.
//
// Host-only (no GPU, no PyTorch): every checked function is CUTLASS_HOST_DEVICE.
// Build with nvcc against the real repository headers, e.g.
//   nvcc -std=c++20 -O1 -I weave_moe/include -I third-party/cutlass/include \
//        -I third-party/deep_jit/include -I /usr/local/cuda/include/cccl \
//        tests/test_corr10_layout_offsets.cu -o /tmp/corr10
// and run one case per process (see tests/test_corr10_layout_offsets.py).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

// The layout headers are shared between the JIT (device) and the host API.
// Give them the host-side assert behaviour that `csrc/utils/exception.hpp`
// provides in the real host build, so an overflow guard is observable as a
// distinct process exit code instead of a device `trap;`.
// `printf` (not `fprintf(stderr, ...)`) keeps the macro valid in the device
// pass of nvcc, which also compiles these __host__ __device__ constructors.
#define DG_UNIFIED_ASSERT(cond) \
    do { \
        if (not (cond)) { \
            std::printf("DG_UNIFIED_ASSERT failed: %s\n", #cond); \
            std::exit(3); \
        } \
    } while (0)

#include <deep_gemm/layout/sym_buffer.cuh>
#include <deep_gemm/layout/mega_moe.cuh>
#include <deep_gemm/layout/nv_moe_workspace.cuh>

static int check(const char* name, const uint64_t got, const uint64_t want) {
    if (got != want) {
        std::fprintf(stderr, "FAIL %s: got %llu want %llu\n", name,
                     static_cast<unsigned long long>(got), static_cast<unsigned long long>(want));
        return 1;
    }
    std::printf("ok %s = %llu\n", name, static_cast<unsigned long long>(got));
    return 0;
}

// SM90: `E_local * R * (R * S_max)` reaches 2^32 elements.  Before the fix the
// product was evaluated in uint32_t and collapsed to 0 *before* sizeof(int).
static int case_nv_moe_src_token_bytes() {
    constexpr uint32_t R = 16, S = 32768, E = 8192, K = 8;
    auto ws = deep_gemm::layout::nv_moe::Workspace(nullptr, R, E, S, K, 3840, 4096);
    const uint64_t elem = static_cast<uint64_t>(E / R) * R * (static_cast<uint64_t>(R) * S);
    const uint64_t want_min = elem * sizeof(int);
    const uint64_t got = ws.get_pre_scatter_bytes();
    if (got < want_min) {
        std::fprintf(stderr, "FAIL nv_moe pre_scatter_bytes: got %llu < src_token region %llu\n",
                     static_cast<unsigned long long>(got), static_cast<unsigned long long>(want_min));
        return 1;
    }
    std::printf("ok nv_moe pre_scatter_bytes = %llu (src_token region %llu)\n",
                static_cast<unsigned long long>(got), static_cast<unsigned long long>(want_min));
    return 0;
}

// SM90: `scatter_slots * max_chunks` also reaches 2^32 words.  The staging
// region is always 32x larger than the chunk-count region, so a lower bound
// cannot expose the wrap: compare against the exact 64-bit layout instead.
static int case_nv_moe_scatter_chunk_words() {
    using WS = deep_gemm::layout::nv_moe::Workspace;
    constexpr uint32_t R = 16, S = 2097152, E = 256, K = 8, H = 8192, RING = 3840;
    auto ws = WS(nullptr, R, E, S, K, RING, H);

    const uint64_t el = E / R;
    const uint64_t ring_blocks = RING / 8u;
    const uint64_t shared_blocks = (S + 7u) / 8u;
    const uint64_t slots = static_cast<uint64_t>(R) * S;
    const uint64_t chunks = H / 64u;
    const uint64_t words = slots * chunks;
    const uint64_t max_combine_chunks = (S + 15u) / 16u;
    const auto a128 = [](uint64_t v) { return (v + 127ull) & ~127ull; };

    uint64_t pre = 128ull;
    pre += static_cast<uint64_t>(E) * 8 * 2;
    pre += el * 8;
    pre += ring_blocks * 4 * 4;
    pre += shared_blocks * 4;
    pre += el * R * (static_cast<uint64_t>(R) * S) * 4;
    pre += static_cast<uint64_t>(ws.num_max_pool_tokens) * sizeof(deep_gemm::layout::nv_moe::TokenSrcMetadata);

    uint64_t want = a128(pre);
    want += slots * H * 2;
    want += slots * sizeof(deep_gemm::layout::nv_moe::ScatterQueueDesc);
    want += slots * 4;
    want += words * 4;
    want += slots * 4;
    want = a128(want);
    want += 4ull * 4ull;
    want = a128(want);
    want += (3ull * R * max_combine_chunks + 2ull * max_combine_chunks) * 4ull;
    want = a128(want);
    want += WS::kWeaveControlBytes;

    return check("nv_moe num_bytes (scatter chunk words)", ws.get_num_bytes(), want);
}

// B300: the same src_token region must be sized identically by the SM100 layout.
static int case_sm100_src_token_bytes() {
    constexpr uint32_t R = 16, S = 32768, E = 8192, K = 8;
    auto ws = deep_gemm::layout::Workspace(nullptr, R, E, S, K, 3840);
    const uint64_t elem = static_cast<uint64_t>(E / R) * R * (static_cast<uint64_t>(R) * S);
    const uint64_t got = ws.get_d1_base_offset();
    const uint64_t want_min = elem * sizeof(int);
    if (got < want_min) {
        std::fprintf(stderr, "FAIL sm100 d1_base_offset: got %llu < src_token region %llu\n",
                     static_cast<unsigned long long>(got), static_cast<unsigned long long>(want_min));
        return 1;
    }
    std::printf("ok sm100 d1_base_offset = %llu (src_token region %llu)\n",
                static_cast<unsigned long long>(got), static_cast<unsigned long long>(want_min));
    return 0;
}

static deep_gemm::layout::MegaMoEBuffer make_buffer(uint32_t R, uint32_t E, uint32_t S,
                                                  uint32_t K, uint32_t H, uint32_t ring) {
    return deep_gemm::layout::MegaMoEBuffer(
        nullptr, H, 2048, R, E, S, K, ring, ring, true, 0);
}

// A legal scale keeps the exact 64-bit D7 capacity.
static int case_d7_capacity_ok() {
    constexpr uint32_t R = 4, S = 16384, E = 64, K = 8, H = 4096;
    auto buf = make_buffer(R, E, S, K, H, 3840);
    const uint64_t slots_per_token = (static_cast<uint64_t>(H) * 2 + 255) / 256;
    const uint64_t want = static_cast<uint64_t>(buf.workspace.num_max_pool_tokens) * slots_per_token + 262144ull;
    return check("d7_queue_capacity", buf.d7_queue_capacity, want);
}

// An overflowing scale must be refused instead of wrapping the queue tail.
static int case_d7_capacity_guard() {
    constexpr uint32_t R = 16, S = 1048576, E = 256, K = 8, H = 4096;
    auto buf = make_buffer(R, E, S, K, H, 3840);
    std::fprintf(stderr, "FAIL d7 guard did not fire (capacity=%u)\n", buf.d7_queue_capacity);
    return 1;
}

int main(int argc, char** argv) {
    if (argc != 2) {
        std::fprintf(stderr, "usage: %s <case>\n", argv[0]);
        return 2;
    }
    const char* c = argv[1];
    if (std::strcmp(c, "nv_moe_src_token") == 0) return case_nv_moe_src_token_bytes();
    if (std::strcmp(c, "nv_moe_scatter_chunks") == 0) return case_nv_moe_scatter_chunk_words();
    if (std::strcmp(c, "sm100_src_token") == 0) return case_sm100_src_token_bytes();
    if (std::strcmp(c, "d7_capacity_ok") == 0) return case_d7_capacity_ok();
    if (std::strcmp(c, "d7_capacity_guard") == 0) return case_d7_capacity_guard();
    std::fprintf(stderr, "unknown case %s\n", c);
    return 2;
}
