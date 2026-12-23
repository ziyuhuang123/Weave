#pragma once

#include <mutex>

#include <c10/cuda/CUDAFunctions.h>
#include <c10/cuda/CUDAGraphsC10Utils.h>
#include <torch/python.h>

#include "../runtime/runtime.hpp"
#include "../utils/exception.hpp"

namespace deep_gemm::locality_domain {

// SM103 (GB300-class) is a dual-die package: two locality domains, 74 SMs each
// on the 148-SM device. TPCs never straddle the die boundary.
static constexpr int kNumDeviceLocalityDomains = 2;
static constexpr int kNumSMsPerTPC = 2;

static int get_num_locality_domains() {
    return kNumDeviceLocalityDomains;
}

// A true SM->die probe needs allocations whose physical home is a locality
// domain (exposed natively on newer CUDA drivers). Keep the default probe
// conservative and rely on the standard even-TPC mapping unless an explicit
// locality tensor is supplied.
static bool is_localization_available() {
    return false;
}

// Canonical fallback used by upstream DeepGEMM when localization is unavailable:
// even TPCs belong to domain 0, odd TPCs to domain 1, and both SMs of a TPC
// share the domain. On 148 SMs this is exactly 37 TPCs / 74 SMs per die.
// Constructed purely on GPU with zero host synchronization so first-use inside
// CUDA graph capture never triggers `.item()` / `.nonzero()` D2H syncs.
// Non-multiple-of-4 SM devices safely fall back to single-domain (all 0s).
static torch::Tensor get_even_sm_locality_domains_for_device(const int device_id) {
    int num_sms = 0;
    DG_CUDA_RUNTIME_CHECK(cudaDeviceGetAttribute(&num_sms, cudaDevAttrMultiProcessorCount, device_id));
    DG_HOST_ASSERT(num_sms > 0);
    const auto device = torch::Device(torch::kCUDA, device_id);
    if (num_sms % (kNumSMsPerTPC * kNumDeviceLocalityDomains) != 0) {
        return torch::zeros({num_sms}, torch::dtype(torch::kUInt8).device(device));
    }
    const auto tpc_idx = torch::arange(
        num_sms / kNumSMsPerTPC,
        torch::dtype(torch::kInt).device(device));
    return (tpc_idx % kNumDeviceLocalityDomains)
        .to(torch::kUInt8)
        .repeat_interleave(kNumSMsPerTPC);
}

static torch::Tensor get_sm_locality_domains() {
    const int device_id = static_cast<int>(c10::cuda::current_device());
    {
        std::lock_guard<std::mutex> lock(runtime->locality_domain_mutex);
        const auto it = runtime->sm_locality_domains_by_device.find(device_id);
        if (it != runtime->sm_locality_domains_by_device.end() and it->second.defined())
            return it->second;
    }
    auto domains = get_even_sm_locality_domains_for_device(device_id);
    if (c10::cuda::currentStreamCaptureStatusMayInitCtx() == c10::cuda::CaptureStatus::None) {
        std::lock_guard<std::mutex> lock(runtime->locality_domain_mutex);
        auto& slot = runtime->sm_locality_domains_by_device[device_id];
        if (not slot.defined())
            slot = domains;
        return slot;
    }
    return domains;
}

static torch::Tensor get_balanced_sm_locality_domains() {
    const int device_id = static_cast<int>(c10::cuda::current_device());
    {
        std::lock_guard<std::mutex> lock(runtime->locality_domain_mutex);
        const auto it = runtime->balanced_sm_locality_domains_by_device.find(device_id);
        if (it != runtime->balanced_sm_locality_domains_by_device.end() and it->second.defined())
            return it->second;
    }
    // The default even-TPC mapping is already balanced across both domains
    // (and single-domain fallback is trivially balanced), so no D2H `.item()`
    // or `.nonzero()` pass is needed.
    auto domains = get_even_sm_locality_domains_for_device(device_id);
    if (c10::cuda::currentStreamCaptureStatusMayInitCtx() == c10::cuda::CaptureStatus::None) {
        std::lock_guard<std::mutex> lock(runtime->locality_domain_mutex);
        auto& slot = runtime->balanced_sm_locality_domains_by_device[device_id];
        if (not slot.defined())
            slot = domains;
        return slot;
    }
    return domains;
}

static void register_apis(pybind11::module_& m) {
    auto submodule = m.def_submodule("locality_domain", "SM/task affinity for GPU locality domains");
    submodule.def("get_num_locality_domains", &get_num_locality_domains);
    submodule.def("is_localization_available", &is_localization_available);
    submodule.def("get_sm_locality_domains", &get_sm_locality_domains);
    submodule.def("get_balanced_sm_locality_domains", &get_balanced_sm_locality_domains);
}

}  // namespace deep_gemm::locality_domain
