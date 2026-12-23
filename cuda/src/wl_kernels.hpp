#pragma once
// The launches of the Weisfeiler-Leman refinement (wl.cu), called by wl.cpp. PODs, raw pointers and streams only: the
// two sides are compiled by different compilers.

#include "mymyr/encoding/wl_launch.hpp"

#include <cuda_runtime_api.h>

namespace mymyr::cuda::detail
{
/// The bytes of scratch that the running sum BatchView::numeric_skip of `graphs` graphs takes besides its entries.
[[nodiscard]] u64 wl_scan_bytes(u64 graphs);

/// Enqueues the launches of p.plan, and before them the running sum if `skip`: the batch needs one.
template<class I>
[[nodiscard]] cudaError_t launch_wl(const encoding::wl::Launch<I>& p, bool skip, cudaStream_t stream);
extern template cudaError_t launch_wl(const encoding::wl::Launch<i32>&, bool, cudaStream_t);
extern template cudaError_t launch_wl(const encoding::wl::Launch<i64>&, bool, cudaStream_t);
}  // namespace mymyr::cuda::detail
