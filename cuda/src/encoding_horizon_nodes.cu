// The launches and the structured count kernel of the relational encoder for horizons whose goal relations have goal nodes
// (KernelFamily::HorizonNodes): encoding_launch.cuh with them. Compiled by nvcc as C++23.

#include "encoding_launch.cuh"

namespace mymyr::cuda::detail
{
template cudaError_t EncodeKernels<KernelFamily::HorizonNodes>::counts(const EncodeParams&, const LaunchShape&,
                                                                       cudaStream_t, const Definition&);
template cudaError_t EncodeKernels<KernelFamily::HorizonNodes>::fills(const EncodeParams&, const LaunchShape&,
                                                                      cudaStream_t, const Definition&);
}  // namespace mymyr::cuda::detail
