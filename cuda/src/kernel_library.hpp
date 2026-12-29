#pragma once
// The interface between the kernel library (libmymyr_cuda_kernels: every device translation unit, a shared object) and
// the host code that links against it (libmymyr_cuda, the Python extension). The library has its own C++ runtime and its
// own instance of the CUDA runtime, so:
//   - PODs, raw pointers and CUDA handles (streams, graphs, memory) cross it, never a standard-library type, an
//     exception or the address of a kernel;
//   - a launcher returns a cudaError_t, a size query a KernelBytes;
//   - the last error of the library's CUDA runtime is not the host's: its launchers consume their errors
//     (cudaGetLastError), and discard_last_error() (cuda/runtime.hpp) clears both.
// The exported symbols are listed in cuda/kernels.map.in.

#include "mymyr/core/types.hpp"

#include <cuda_runtime_api.h>

namespace mymyr::cuda::detail
{
/// A number of bytes that a query of the kernel library computed, or why it could not (`what`: a string of the library).
struct KernelBytes
{
    u64 bytes = 0;
    cudaError_t error = cudaSuccess;
    const char* what = "";
};

/// Thrown and caught inside the kernel library.
struct KernelFailure
{
    cudaError_t error;
    const char* what;
};
inline void require(cudaError_t error, const char* what)
{
    if (error != cudaSuccess)
        throw KernelFailure{error, what};
}

/// The body of an exported size query.
template<class Query>
KernelBytes kernel_bytes(Query&& query) noexcept
{
    try
    {
        return {query(), cudaSuccess, ""};
    }
    catch (const KernelFailure& failure)
    {
        return {0, failure.error, failure.what};
    }
    catch (...)
    {
        return {0, cudaErrorUnknown, "a query of the kernel library"};
    }
}
/// The body of an exported launcher that may fail besides its launches.
template<class Launch>
cudaError_t kernel_launch(Launch&& launch) noexcept
{
    try
    {
        return launch();
    }
    catch (const KernelFailure& failure)
    {
        return failure.error;
    }
    catch (...)
    {
        return cudaErrorUnknown;
    }
}

/// Host side (runtime.cpp): the bytes of a query, or the CudaError of its failure.
[[nodiscard]] u64 bytes_of(const KernelBytes& query);

/// "CUDA <nvcc version>, <GPU code>" of the kernel library (cuda::build_info()).
[[nodiscard]] const char* kernel_library_build_info() noexcept;
/// cudaGetLastError() in the kernel library's runtime, discarded.
void kernel_library_discard_error() noexcept;

// The size queries behind the functions of the same names without "query_" (encoding_kernels.hpp,
// encoding_collate.hpp, env_kernels.hpp).
KernelBytes query_totals_scan_temp_bytes(u64 length, bool wide) noexcept;
KernelBytes query_collation_scan_bytes(u64 graphs, u64 cells) noexcept;
KernelBytes query_horizon_builder_scratch_bytes(u64 capacity, bool merge) noexcept;
KernelBytes query_space_horizon_builder_scratch_bytes(u32 states, u64 edges, u32 graphs) noexcept;
KernelBytes query_instance_thresholds_scratch(u32 n) noexcept;
}  // namespace mymyr::cuda::detail
