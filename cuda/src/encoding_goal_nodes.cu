// The launches and count kernels of the relational encoder for the contexts whose goal relations share nodes
// (ContextView::goal_nodes): encoding_launch.cuh with the goal nodes. Compiled by nvcc as C++23.

#include "encoding_launch.cuh"

namespace mymyr::cuda::detail
{
template struct EncodeKernels<KernelFamily::Nodes>;
}  // namespace mymyr::cuda::detail
