// The kernels of the perfect heuristic of state rows (row_heuristic_kernels.hpp): a hash table over the full state rows
// of every instance's state space, and a lookup per row. Compiled by nvcc as C++23; includes only the device-code
// subset.

#include "row_heuristic_kernels.hpp"

#include "mymyr/core/hash.hpp"
#include "mymyr/rl/row_status.hpp"

namespace mymyr::cuda::rowh
{
namespace
{
constexpr unsigned k_block = 256;

__global__ void k_distance_table(Distances d, u32* table)
{
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < d.n; i += u64{gridDim.x} * blockDim.x)
    {
        const u64* row = d.rows + i * d.stride;
        u32 j = static_cast<u32>(hash::state(row, d.words, row + d.words, d.numeric)) & d.mask;
        // the states of a space are distinct: every state takes a slot of its own
        while (atomicCAS(table + j, 0u, static_cast<u32>(i) + 1u) != 0u)
            j = (j + 1) & d.mask;
    }
}

__global__ void k_distance_values(const i32* unit, const f64* cost, u32 n, f32* value)
{
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < n; i += u64{gridDim.x} * blockDim.x)
        value[i] = unit ? (unit[i] < 0 ? __builtin_huge_valf() : static_cast<f32>(unit[i])) : static_cast<f32>(cost[i]);
}

/// Whether state `id` of the space is the state of the atom words `row` (`words` of them: the row's instance's) and the
/// numeric words `numbers`: the atom words with those past the shorter of the two zero, and the numeric words bit for
/// bit.
__device__ bool same_state(const Distances& d, u32 id, const u64* row, u32 words, const u64* numbers)
{
    const u64* state = d.rows + u64{id} * d.stride;
    const u32 m = words < d.words ? words : d.words;
    for (u32 w = 0; w < m; ++w)
        if (row[w] != state[w])
            return false;
    for (u32 w = m; w < words; ++w)
        if (row[w])
            return false;
    for (u32 w = m; w < d.words; ++w)
        if (state[w])
            return false;
    for (u32 w = 0; w < d.numeric; ++w)
        if (numbers[w] != state[d.words + w])
            return false;
    return true;
}

__global__ void k_distance_rows(Call c)
{
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < c.rows; i += u64{gridDim.x} * blockDim.x)
    {
        const u32 id = c.task_ids ? static_cast<u32>(c.task_ids[i]) : 0u;
        const u64* row = c.states + i * c.stride;
        u8 status = rl::k_row_task_id;
        f32 value = rl::row_nan();
        if (id < c.instances)
            status = rl::row_status(row, c.words, c.instance_words[id], c.slots[id], nullptr, nullptr, 0);
        if (!status)
        {
            const Distances d = c.distances[id];
            status = rl::k_row_outside;
            if (d.n)
            {
                // the atom words past the instance's are padding, never read; the numeric words follow all of them
                const u32 words = c.instance_words[id];
                const u64* numbers = row + c.words;
                u32 j = static_cast<u32>(hash::state(row, words, numbers, d.numeric)) & d.mask;
                for (;; j = (j + 1) & d.mask)
                {
                    const u32 v = d.table[j];
                    if (!v)
                        break;
                    if (same_state(d, v - 1, row, words, numbers))
                    {
                        status = 0;
                        value = d.value[v - 1];
                        break;
                    }
                }
            }
        }
        c.status[i] = status;
        c.value[i] = value;
    }
}

unsigned grid(u64 n)
{
    const u64 blocks = (n + k_block - 1) / k_block;
    return static_cast<unsigned>(blocks < 65535 ? blocks : 65535);
}
}  // namespace

cudaError_t launch_distance_table(const Distances& d, u32* table, cudaStream_t s)
{
    if (d.n == 0)
        return cudaSuccess;
    k_distance_table<<<grid(d.n), k_block, 0, s>>>(d, table);
    return cudaGetLastError();
}

cudaError_t launch_distance_values(const i32* unit, const f64* cost, u32 n, f32* value, cudaStream_t s)
{
    if (n == 0)
        return cudaSuccess;
    k_distance_values<<<grid(n), k_block, 0, s>>>(unit, cost, n, value);
    return cudaGetLastError();
}

cudaError_t launch_distance_rows(const Call& c, cudaStream_t s)
{
    if (c.rows == 0)
        return cudaSuccess;
    k_distance_rows<<<grid(c.rows), k_block, 0, s>>>(c);
    return cudaGetLastError();
}
}  // namespace mymyr::cuda::rowh
