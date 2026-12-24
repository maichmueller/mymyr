// The count and fill kernels of the relational encoder for the contexts with added or kept parts of the goals
// (ContextView::previous): encoding_lanes.cuh with the previous states of the rows and the goal nodes. Compiled by nvcc
// as C++23.

#include "encoding_lanes.cuh"

namespace mymyr::cuda::detail
{
template struct EncodeKernels<KernelFamily::Previous>;
}  // namespace mymyr::cuda::detail
