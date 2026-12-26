#pragma once
// The largest dynamic shared memory that a kernel may be launched with. The attribute belongs to the kernel on a device,
// not to a launch: it only ever rises here, so that a thread cannot lower it between another thread's call and launch.

#include "mymyr/core/types.hpp"

#include <cuda_runtime_api.h>

#include <map>
#include <mutex>
#include <utility>

namespace mymyr::cuda
{
/// Raises the maximum of `kernel` on the current device to at least `bytes`.
inline cudaError_t allow_dynamic_shared(const void* kernel, u64 bytes)
{
    static std::mutex lock;
    static std::map<std::pair<const void*, int>, u64> allowed;
    int device = 0;
    if (const cudaError_t e = cudaGetDevice(&device); e != cudaSuccess)
        return e;
    const std::lock_guard guard(lock);
    u64& have = allowed[{kernel, device}];
    if (bytes <= have)
        return cudaSuccess;
    const cudaError_t e = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes));
    if (e == cudaSuccess)
        have = bytes;
    return e;
}
}  // namespace mymyr::cuda
