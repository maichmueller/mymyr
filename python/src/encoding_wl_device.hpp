#pragma once
// Calls of the Weisfeiler-Leman refinement on batches in device memory (encoding_wl_device_bindings.cpp), for the
// bindings of torch and the XLA FFI targets of JAX. They work on no Python object.

#include "encoding_wl.hpp"

#include "mymyr/encoding/wl_launch.hpp"

#include <cuda_runtime_api.h>

namespace mymyr::python
{
/// The bytes of device memory that a call needs beside its results. Of the arrays only the extents count.
[[nodiscard]] u64 wl_device_scratch(const PyWlRule& rule, const encoding::wl::Request& request,
                                    const WlArraysArg& arrays, const WlExtentsArg& extents);

/// Puts the rule into the memory of a device, once for each device, which allocates and waits.
void wl_device_upload(const PyWlRule& rule, int device);

/// Enqueues a refinement of arrays in the memory of `device` on `stream`. The first call of a rule on a device puts it
/// there; a call on a stream that captures a graph throws std::invalid_argument without one before it. `scratch` is
/// aligned to 256 bytes. The rule must outlive the work and the graphs that captured it.
void wl_device_enqueue(const PyWlRule& rule, const encoding::wl::Request& request, const WlArraysArg& arrays,
                       const WlExtentsArg& extents, const WlCountsArg& counts, const WlResultsArg& results,
                       void* scratch, u64 bytes, int device, cudaStream_t stream);
}  // namespace mymyr::python
