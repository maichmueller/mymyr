// The kernels of encoding_sets.cu for rows that bring a previous state. Compiled by nvcc as C++23.

#include "encoding_lanes.cuh"

namespace mymyr::cuda::detail
{
template cudaError_t EncodeKernels<KernelFamily::PreviousSets>::counts(const EncodeParams&, const LaunchShape&,
                                                                       cudaStream_t, const CustomBlock*);
template cudaError_t EncodeKernels<KernelFamily::PreviousSets>::fills(const EncodeParams&, const LaunchShape&,
                                                                      cudaStream_t, const CustomBlock*);
template u64 EncodeKernels<KernelFamily::PreviousSets>::custom_count_static();
template u64 EncodeKernels<KernelFamily::PreviousSets>::custom_fill_static(bool);
}  // namespace mymyr::cuda::detail
