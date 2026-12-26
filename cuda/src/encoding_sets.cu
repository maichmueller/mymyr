// The launches and count kernels of the definitions with node sets over literals, atoms and actions and of their relations
// (encoding/detail/node_sets.hpp): the custom kernels of encoding_launch.cuh alone, since a preset has no such sets.
// Compiled by nvcc as C++23.

#include "encoding_launch.cuh"

namespace mymyr::cuda::detail
{
template cudaError_t EncodeKernels<KernelFamily::Sets>::counts(const EncodeParams&, const LaunchShape&, cudaStream_t,
                                                               const Definition&);
template cudaError_t EncodeKernels<KernelFamily::Sets>::fills(const EncodeParams&, const LaunchShape&, cudaStream_t,
                                                              const Definition&);
template u64 EncodeKernels<KernelFamily::Sets>::custom_count_static();
template u64 EncodeKernels<KernelFamily::Sets>::custom_fill_static(bool);
}  // namespace mymyr::cuda::detail
