// What the kernel library says about itself, and the part of the host's error handling that concerns its runtime
// (kernel_library.hpp).

#include "kernel_library.hpp"

namespace mymyr::cuda::detail
{
const char* kernel_library_build_info() noexcept { return "CUDA " MYMYR_CUDA_TOOLKIT_VERSION ", " MYMYR_CUDA_CODE; }

void kernel_library_discard_error() noexcept { (void)cudaGetLastError(); }
}  // namespace mymyr::cuda::detail
