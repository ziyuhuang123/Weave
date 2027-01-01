#include "routing_pick.cuh"

namespace deep_gemm::routing_features {

cudaError_t enqueue_fixed_table(
    const int32_t* vec, int64_t* rows, int64_t* hist, const double* params,
    const int32_t* meta, const double* adtab, const int32_t* bms,
    int E, int world, int n_bm, int variants, int ref, int ref_bm,
    double guard, double scale, int32_t* out_idx, double* out_time,
    cudaStream_t stream) {
    return launch_pick_fixed(
        vec, rows, hist, params, meta, adtab, bms, E, world, n_bm, variants,
        ref, ref_bm, guard, scale, out_idx, out_time, stream);
}

}  // namespace deep_gemm::routing_features
