// The layout and key functions of mymyr/rl/batch_search_layout.hpp in device code, for test_batch_search_layout.cpp.

#include "batch_search_layout.hpp"

namespace
{
__global__ void k_batch_search_layout(const mymyr::test::KeyCase* cases, mymyr::u32 n, mymyr::test::KeyValues* out,
                                      mymyr::rl::BatchSearchArrays a)
{
    namespace bs = mymyr::rl::batch_search;
    const mymyr::u32 i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        out[i] = mymyr::test::key_values(cases[i]);
    if (i < a.searches)
        a.control[mymyr::usize{i} * bs::k_control_words + bs::k_status] =
            bs::status_code(mymyr::search::SearchStatus::Solved);
}
}  // namespace

namespace mymyr::test
{
cudaError_t launch_batch_search_layout(const KeyCase* cases, u32 n, KeyValues* out,
                                       const rl::BatchSearchArrays& arrays, cudaStream_t s)
{
    const u32 most = n > arrays.searches ? n : arrays.searches;
    if (most)
        k_batch_search_layout<<<(most + 255) / 256, 256, 0, s>>>(cases, n, out, arrays);
    return cudaGetLastError();
}
}  // namespace mymyr::test
