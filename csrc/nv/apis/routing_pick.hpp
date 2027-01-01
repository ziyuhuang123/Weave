#pragma once
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cuda_runtime_api.h>
#include <torch/python.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <c10/cuda/CUDAException.h>
#include <pybind11/stl.h>
#include "../../common/routing_cost_core.hpp"
#include <vector>

namespace deep_gemm::routing_features {

// Defined by the separately compiled .cu shim.
cudaError_t enqueue_fixed_table(
    const int32_t* vec, int64_t* rows, int64_t* hist, const double* params,
    const int32_t* meta, const double* adtab, const int32_t* bms,
    int E, int world, int n_bm, int variants, int ref, int ref_bm,
    double guard, double scale, int32_t* out_idx, double* out_time,
    cudaStream_t stream);

class FixedRoutingPicker {
    static constexpr int kCoeff = kHwCoeffStride, kMeta = kHwMetaStride;
    static constexpr int kHeader = kHwMetaHeader, kLut = kHwTileLutLen;
    int device_, E_, world_, ref_, epr_, n_bm_, variants_;
    cudaStream_t stream_;
    at::Tensor bms_, params_, meta_, adtab_, rows_, hist_;

    at::TensorOptions options(at::ScalarType type) const {
        return at::TensorOptions().device(at::kCUDA, device_).dtype(type);
    }
    template <typename T>
    at::Tensor upload(const std::vector<T>& src, at::ScalarType type) {
        auto dst = at::empty({static_cast<int64_t>(src.size())}, options(type));
        C10_CUDA_CHECK(cudaMemcpyAsync(dst.data_ptr(), src.data(), src.size() * sizeof(T),
                                      cudaMemcpyHostToDevice, stream_));
        return dst;
    }

public:
    FixedRoutingPicker(int device, int experts, int world, int ref,
                       std::vector<int32_t> bms, std::vector<double> params,
                       std::vector<int32_t> meta, std::vector<double> adtab)
        : device_(device), E_(experts), world_(world), ref_(ref) {
        TORCH_CHECK(device >= 0 && device < c10::cuda::device_count(), "invalid CUDA device");
        c10::cuda::CUDAGuard device_guard(at::Device(at::kCUDA, device_));
        stream_ = at::cuda::getCurrentCUDAStream(device_).stream();
        TORCH_CHECK((world == 4 || world == 8) && E_ >= world && E_ <= 512 && E_ % world == 0,
                    "experts/world violate kernel constraints");
        TORCH_CHECK(!bms.empty() && bms.size() <= 256, "invalid bms length");
        TORCH_CHECK(meta.size() >= kHeader + kMeta && (meta.size() - kHeader) % kMeta == 0,
                    "invalid packed meta shape");
        epr_ = E_ / world;
        n_bm_ = static_cast<int>(bms.size());
        TORCH_CHECK(meta.size() <= kHeader + 128 * kMeta, "too many variants");
        variants_ = static_cast<int>((meta.size() - kHeader) / kMeta);
        TORCH_CHECK(variants_ >= 1 && variants_ <= 128, "invalid variant count");
        TORCH_CHECK(params.size() == static_cast<size_t>(variants_) * kCoeff,
                    "params must have variants * 24 coefficients");
        TORCH_CHECK(ref >= -1 && ref < variants_, "invalid default variant index");
        TORCH_CHECK(meta[0] == kHwMetaMagic && meta[1] == world && meta[2] == epr_ &&
                    meta[3] == n_bm_, "invalid packed meta header");
        for (int i = 0; i < n_bm_; ++i)
            TORCH_CHECK(bms[i] > 0 && bms[i] <= kLut && (i == 0 || bms[i] > bms[i - 1]),
                        "bms must be strictly increasing and in [1, 256]");
        const auto finite = [](const std::vector<double>& x) {
            return std::all_of(x.begin(), x.end(), [](double v) { return std::isfinite(v); });
        };
        TORCH_CHECK(finite(params) && finite(adtab), "non-finite coefficient or LUT entry");
        for (int v = 0; v < variants_; ++v) {
            const int32_t* m = meta.data() + kHeader + v * kMeta;
            const double* p = params.data() + v * kCoeff;
            const int32_t flags = m[2];
            const bool split = (flags & kHwFlagSplit) != 0;
            constexpr int hopper = kHwFlagPerExpert | kHwFlagAdditiveReload |
                                   kHwFlagUnifiedTile | kHwFlagSymEpiOverlap;
            TORCH_CHECK(m[0] >= 0 && m[0] < n_bm_ && m[1] >= 0 && m[1] < n_bm_,
                        "invalid bms column index");
            TORCH_CHECK(flags == 0 || flags == hopper || flags == (hopper | kHwFlagSplit), "unsupported packed flags");
            TORCH_CHECK(m[4] > 0 && m[4] <= kLut && m[9] >= 0 && m[9] <= kLut &&
                        (!split || m[9] > 0), "invalid candidate block size");
            TORCH_CHECK(m[5] >= 0 && m[6] >= 0 && int64_t(m[5]) + m[6] > 0 && m[7] > 0,
                        "invalid candidate shape");
            TORCH_CHECK(m[8] == (split ? 2 : 1),
                        "incorrect LUT slot count");
            TORCH_CHECK(bms[m[0]] == m[4] && (!split || bms[m[1]] == m[9]),
                        "block-size/LUT column mismatch");
            TORCH_CHECK(p[20] == static_cast<double>(epr_), "coefficient epr mismatch");
            const int64_t off = m[3], need = int64_t(m[8]) * kLut;
            TORCH_CHECK(off >= 0 && off <= static_cast<int64_t>(adtab.size()) &&
                        need <= static_cast<int64_t>(adtab.size()) - off, "unsafe LUT range");
        }
        cudaStreamCaptureStatus capture;
        C10_CUDA_CHECK(cudaStreamIsCapturing(stream_, &capture));
        TORCH_CHECK(capture == cudaStreamCaptureStatusNone, "prepare table outside graph capture");
        bms_ = upload(bms, at::kInt);
        params_ = upload(params, at::kDouble);
        meta_ = upload(meta, at::kInt);
        adtab_ = upload(adtab, at::kDouble);
        // Cold construction owns the host vectors until all four uploads finish.
        C10_CUDA_CHECK(cudaStreamSynchronize(stream_));
        rows_ = at::empty({world_ * (18 + n_bm_)}, options(at::kLong));
        hist_ = at::empty({E_}, options(at::kLong));
    }

    // The side stream owns all launches, including graph capture. The caller
    // retains the picker and its input and output buffers across graph replays.
    void run(const at::Tensor& vec, int ref_bm, double guard, double scale,
             const at::Tensor& selected, const at::Tensor& scores) {
        const auto checked = [&](const at::Tensor& t, at::ScalarType type, int size) {
            return t.is_cuda() && t.device().index() == device_ && t.scalar_type() == type &&
                   t.dim() == 1 && t.numel() == size && t.is_contiguous() && !t.is_neg();
        };
        TORCH_CHECK(checked(vec, at::kInt, E_ + 2 * world_), "expected CUDA int32 routing counts");
        TORCH_CHECK(checked(selected, at::kInt, 1) && checked(scores, at::kDouble, 2) &&
                    !scores.requires_grad(), "expected int32 index and float64 score buffers");
        TORCH_CHECK(!vec.is_alias_of(selected) && !vec.is_alias_of(scores) &&
                    !selected.is_alias_of(scores), "picker buffers must not alias");
        TORCH_CHECK(ref_bm == -1 || (ref_bm > 0 && ref_bm <= kLut), "invalid reference block");
        TORCH_CHECK(std::isfinite(guard) && guard >= 0.0, "invalid guard");
        TORCH_CHECK(std::isfinite(scale) && scale > 0.0 && scale <= 1.e6, "invalid scale");
        c10::cuda::CUDAGuard device_guard(at::Device(at::kCUDA, device_));
        TORCH_CHECK(at::cuda::getCurrentCUDAStream(device_).stream() == stream_,
                    "run must use the creation stream");
        C10_CUDA_CHECK(enqueue_fixed_table(
            vec.data_ptr<int32_t>(), rows_.data_ptr<int64_t>(), hist_.data_ptr<int64_t>(),
            params_.data_ptr<double>(), meta_.data_ptr<int32_t>(), adtab_.data_ptr<double>(),
            bms_.data_ptr<int32_t>(), E_, world_, n_bm_, variants_, ref_, ref_bm,
            guard, scale, selected.data_ptr<int32_t>(), scores.data_ptr<double>(),
            stream_));
    }
};

inline void register_cuda_picker(pybind11::module_& m) {
    pybind11::class_<FixedRoutingPicker>(m, "_FixedRoutingPicker")
        .def(pybind11::init<int, int, int, int, std::vector<int32_t>, std::vector<double>,
                           std::vector<int32_t>, std::vector<double>>(),
             pybind11::arg("device"), pybind11::arg("experts"), pybind11::arg("world"),
             pybind11::arg("ref"), pybind11::arg("bms"), pybind11::arg("params"),
             pybind11::arg("meta"), pybind11::arg("adtab"))
        .def("run", &FixedRoutingPicker::run, pybind11::arg("vec"),
             pybind11::arg("ref_bm"), pybind11::arg("guard"), pybind11::arg("scale"),
             pybind11::arg("selected"), pybind11::arg("scores"),
             "Enqueue one selection from validated nonnegative routing counts");
}

}  // namespace deep_gemm::routing_features
