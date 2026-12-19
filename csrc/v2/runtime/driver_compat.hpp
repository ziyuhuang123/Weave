#pragma once

// ---------------------------------------------------------------------------
// Verbatim upstream DeepJIT lazy driver declarations -- DO NOT EDIT THE BODY.
// Source: sgl-project/DeepGEMM release/v0.2.9 (a40e4ac), third-party/deep_jit
//         include/deep_jit/backend/cuda/driver.hpp, DeepJIT 3732a3b, MIT License.
//
// weave pins an older DeepJIT (e5bdee2) that predates the VMM entry points.  The v2 host
// snapshot's `runtime/locality_domain.hpp` / `runtime/mlopart.hpp` need them, so the
// missing declarations are added here instead of bumping the submodule (which every
// other weave kernel builds against).  `DJ_DECL_LAZY_DL_FUNCTION` expands to a `static`
// template, so these are TU-local and cannot interpose on weave's own driver loaders.
// ---------------------------------------------------------------------------

#include <deep_jit/backend/cuda/driver.hpp>

namespace deep_jit::cuda::driver {

DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuDeviceGet);
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuDeviceGetAttribute);
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuStreamBatchMemOp);

// VMM operations
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuMemAddressFree)
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuMemAddressReserve)
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuMemCreate)
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuMemExportToShareableHandle)
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuMemGetAccess)
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuMemGetAllocationGranularity)
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuMemGetAllocationPropertiesFromHandle)
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuMemImportFromShareableHandle)
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuMemMap)
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuMemMapArrayAsync)
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuMemRelease)
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuMemRetainAllocationHandle)
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuMemSetAccess)
DJ_DECL_LAZY_DL_FUNCTION(get_cuda_handle, cuMemUnmap)

}  // namespace deep_jit::cuda::driver
