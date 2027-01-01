// Independent check of Weave III-C, Eqs. (1) and (2), arXiv:2611.27765v1.
// Compile this test translation unit without fast math or FP contraction.
// All rates use decimal GB/s or TFLOP/s. Times are in microseconds. Byte
// widths may be fractional. Nc and Ne are per-device warp counts, including
// a possible mix of different per-SM splits. Rates are supplied by the caller.
//
// This evaluator has no collective and never launches a routed MoE kernel.
// Production kernels that require a common layout cannot consume potentially
// different rank-local choices without a compatible transport protocol.
#if defined(__HIPCC__)
#include <hip/hip_runtime.h>
#elif defined(__CUDACC__)
#include <cuda_runtime.h>
#endif
#include <math.h>
#include <stdint.h>

#if defined(__HIPCC__) || defined(__CUDACC__)
#define WEAVE_EQUATION __device__ __forceinline__
#else
#define WEAVE_EQUATION inline
#endif

namespace weave_audit {
static constexpr int kMaxCandidates = 128;
enum Path : int32_t { epi = 0, comm = 1 };
enum Epilogue : int32_t { shared_registers = 0, independent = 1 };

struct Hardware {
    double B_mem, B_link, b_pull, b_scat;  // GB/s; latter two per warp
    double T_hoff;                         // microseconds
};
struct GpuInput {
    const int32_t* m;
    int32_t n_experts, n_candidates;
    int32_t D_in, M_out, H, I;
    double b_w, b_a, b_o;
    Hardware hw;
};
struct Candidate {
    int32_t Nc, Ne, B, path, epilogue;
    double P_tc, B_epi;
};

namespace detail {
WEAVE_EQUATION double inf() { return HUGE_VAL; }
WEAVE_EQUATION bool pos(double x) { return x > 0.0 && x < HUGE_VAL; }
WEAVE_EQUATION bool nonneg(double x) { return x >= 0.0 && x < HUGE_VAL; }
WEAVE_EQUATION double add(double a, double b) { return a + b; }
WEAVE_EQUATION double mul(double a, double b) { return a * b; }
WEAVE_EQUATION double div(double a, double b) { return a / b; }
WEAVE_EQUATION double max2(double a, double b) {
    if (a != a) return a;
    if (b != b) return b;
    return a > b ? a : b;
}

WEAVE_EQUATION double evaluate(const GpuInput& p, const Candidate& c) {
    if (p.m == nullptr || p.n_experts <= 0 || p.D_in < 0 || p.M_out < 0 ||
        p.H <= 0 || p.I <= 0 || c.Nc < 0 || c.Ne < 0 || c.B <= 0 ||
        (c.path != epi && c.path != comm) ||
        (c.epilogue != shared_registers && c.epilogue != independent) ||
        !pos(p.b_w) || !pos(p.b_a) || !pos(p.b_o) ||
        !pos(c.P_tc) || !pos(c.B_epi) || !pos(p.hw.B_mem) ||
        !pos(p.hw.B_link) || !pos(p.hw.b_pull) || !pos(p.hw.b_scat) ||
        !nonneg(p.hw.T_hoff)) return inf();

    double U = 0.0, M = 0.0;
    for (int32_t j = 0; j < p.n_experts; ++j) {
        const int32_t mj = p.m[j];
        if (mj < 0) return inf();
        const int64_t u = ((int64_t)mj + (int64_t)c.B - 1) / (int64_t)c.B;
        U = add(U, (double)u);
        M = add(M, (double)mj);
    }
    const double H = (double)p.H, I = (double)p.I, B = (double)c.B;
    const double F = mul(mul(mul(mul(U, B), 6.0), H), I);
    const double V = add(mul(mul(mul(mul(U, 3.0), H), I), p.b_w),
                         mul(mul(M, p.b_a), add(H, I)));
    const double Tmma = max2(div(F, mul(1e6, c.P_tc)),
                             div(V, mul(1e3, p.hw.B_mem)));
    const double Tepi = div(mul(M, add(mul(p.b_a, I), mul(p.b_o, H))),
                            mul(1e3, c.B_epi));
    const double Tcomp = c.epilogue == independent ? max2(Tmma, Tepi)
                                                   : add(Tmma, Tepi);
    double pull = 0.0, scatter = 0.0;
    if (p.D_in != 0) {
        if (c.Nc == 0) return inf();
        const double capacity = mul((double)c.Nc, p.hw.b_pull);
        const double denom = p.hw.B_link < capacity ? p.hw.B_link : capacity;
        pull = div(mul(mul((double)p.D_in, H), p.b_a), mul(1e3, denom));
    }
    if (p.M_out != 0) {
        const int32_t warps = c.path == comm ? c.Nc : c.Ne;
        if (warps == 0) return inf();
        const double capacity = mul((double)warps, p.hw.b_scat);
        const double denom = p.hw.B_link < capacity ? p.hw.B_link : capacity;
        scatter = div(mul(mul((double)p.M_out, H), p.b_o), mul(1e3, denom));
    }
    const double T = c.path == comm
        ? max2(add(pull, scatter), add(Tcomp, p.hw.T_hoff))
        : max2(pull, add(Tcomp, scatter));
    return T >= 0.0 && T < HUGE_VAL ? T : inf();
}
}  // namespace detail

// A candidate with nonzero traffic and no available warps is infeasible.
// Scan in input order for deterministic ties. Return -1 if no plan is viable.
WEAVE_EQUATION int32_t choose(const double* scores, int count) {
    int32_t winner = -1;
    double best = detail::inf();
    for (int i = 0; i < count; ++i) {
        if (scores[i] < best) {
            best = scores[i];
            winner = i;
        }
    }
    return winner;
}

#if defined(__HIPCC__) || defined(__CUDACC__)
__global__ void evaluate_kernel(GpuInput p, const Candidate* candidates,
                                double* costs, int32_t* best) {
    // One CTA on the current device. No cross-rank maximum or common winner.
    const int tid = static_cast<int>(threadIdx.x);
    if (tid < p.n_candidates) costs[tid] = detail::evaluate(p, candidates[tid]);
    __syncthreads();
    if (tid == 0) *best = choose(costs, p.n_candidates);
}
#endif
}  // namespace weave_audit

#undef WEAVE_EQUATION

// Input and candidate buffers are trusted and must outlive stream completion.
// All pointers are local device addresses for GPU builds and host addresses
// for the CPU reference. Both output buffers must be disjoint from the inputs.
extern "C" int weave_paper_policy(weave_audit::GpuInput input,
                                  const weave_audit::Candidate* candidates,
                                  double* costs, int32_t* best, void* stream) {
    using namespace weave_audit;
    if (!input.m || !candidates || !costs || !best || input.n_experts <= 0 ||
        input.n_candidates <= 0 || input.n_candidates > kMaxCandidates) return 1;
#if defined(__HIPCC__)
    hipLaunchKernelGGL(evaluate_kernel, dim3(1), dim3(kMaxCandidates), 0,
                       static_cast<hipStream_t>(stream), input, candidates, costs, best);
    return static_cast<int>(hipGetLastError());
#elif defined(__CUDACC__)
    evaluate_kernel<<<1, kMaxCandidates, 0, static_cast<cudaStream_t>(stream)>>>(
        input, candidates, costs, best);
    return static_cast<int>(cudaGetLastError());
#else
    (void)stream;
    for (int i = 0; i < input.n_candidates; ++i)
        costs[i] = detail::evaluate(input, candidates[i]);
    *best = choose(costs, input.n_candidates);
    return 0;
#endif
}
