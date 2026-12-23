// The kernel of the goals of state rows (include/mymyr/cuda/row_goal_kernels.hpp). Compiled by nvcc as C++23; includes
// only the device-code subset.

#include "mymyr/cuda/row_goal_kernels.hpp"

namespace mymyr::cuda::rowk
{
namespace
{
constexpr unsigned k_block = 256;

/// Count: the parts that do not hold are counted, else a row stops at the first of them. HasMasks: the goals are `m`'s.
template<bool Count, bool HasMasks>
__global__ void k_row_goals(rl::dev::RowGoalView v, Rows r, Masks m)
{
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < r.rows; i += u64{gridDim.x} * blockDim.x)
    {
        const u64* row = r.states + i * r.stride;
        const u32 id = r.task_ids ? static_cast<u32>(r.task_ids[i]) : 0u;
        const u64* pos = nullptr;
        const u64* neg = nullptr;
        if constexpr (HasMasks)
        {
            const u64 at = m.rows == 1 ? 0 : i * m.words;
            pos = m.pos + at;
            neg = m.neg + at;
        }
        u8 status = rl::k_row_task_id;
        if (id < v.count)
            status = rl::row_status(row, r.words, v.instances[id].words, v.instances[id].slots, pos, neg, m.words);
        if (r.status)
            r.status[i] = status;
        if (!r.holds && !r.count)
            continue;
        i32 open = -1;
        if (!status)
        {
            if constexpr (HasMasks)
                open = rl::dev::open_literals<!Count>(row, r.words, pos, neg, m.words);
            else
                open = rl::dev::open_parts<!Count>(v, id, row, r.words, r.derived + i * r.derived_words);
        }
        if (r.holds)
            r.holds[i] = open == 0;
        if constexpr (Count)
            r.count[i] = open;
    }
}
}  // namespace

cudaError_t launch_row_goals(const rl::dev::RowGoalView& v, const Rows& r, const Masks* goals, cudaStream_t s)
{
    if (r.rows == 0)
        return cudaSuccess;
    if (!r.states || !v.instances)
        return cudaErrorInvalidValue;
    const u64 blocks = (r.rows + k_block - 1) / k_block;
    const auto grid = static_cast<unsigned>(blocks < 65535 ? blocks : 65535);
    if (goals && r.count)
        k_row_goals<true, true><<<grid, k_block, 0, s>>>(v, r, *goals);
    else if (goals)
        k_row_goals<false, true><<<grid, k_block, 0, s>>>(v, r, *goals);
    else if (r.count)
        k_row_goals<true, false><<<grid, k_block, 0, s>>>(v, r, Masks{});
    else
        k_row_goals<false, false><<<grid, k_block, 0, s>>>(v, r, Masks{});
    return cudaGetLastError();
}
}  // namespace mymyr::cuda::rowk
