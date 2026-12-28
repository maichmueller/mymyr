// The kernels of mymyr::cuda::RowCosts (mymyr/cuda/row_costs.hpp): rl::StepCosts::actions, action by action.

#include "row_costs_kernels.hpp"

namespace mymyr::cuda::costs
{
namespace
{
constexpr u32 k_block = 256;

__device__ __forceinline__ f32 row_cost(const RowView& v, const RowActions& a, u64 i)
{
    const i32 schema = a.schema[i];
    const i64 parent = a.parent ? i64{a.parent[i]} : static_cast<i64>(i / a.per_state);
    if (schema < 0 || parent < 0)
        return 0.0f;
    const f32 nan = static_cast<f32>(nan_value());
    if (static_cast<u64>(parent) >= a.states)
        return nan;
    const i32 id = a.ids ? a.ids[parent] : 0;
    if (id == -1)
        return 0.0f;
    if (id < 0 || static_cast<u32>(id) >= v.instances)
        return nan;
    const u32 k = static_cast<u32>(id), x = static_cast<u32>(schema);
    if (x >= v.programs[v.domain_of[k]].num_schemas)
        return nan;
    const u32 arity = v.arity[u64{k} * v.schemas + x];
    if (arity > a.width)
        return nan;
    const u32* binding = reinterpret_cast<const u32*>(a.binding) + i * a.width;
    for (u32 j = 0; j < arity; ++j)
        if (binding[j] >= v.objects[k])
            return nan;
    return step_at(v.programs, v.domain_of, v.local_of, k, x, binding);
}

__global__ void k_row_costs(RowView v, RowActions a, f32* out)
{
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < a.count; i += u64{gridDim.x} * blockDim.x)
        out[i] = row_cost(v, a, i);
}

__global__ void k_pad_costs(const f32* cost, const i32* index, const u8* mask, u64 n, f32* out)
{
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < n; i += u64{gridDim.x} * blockDim.x)
        out[i] = mask[i] ? cost[index[i]] : 0.0f;
}

unsigned grid_of(u64 n)
{
    const u64 blocks = (n + k_block - 1) / k_block;
    return static_cast<unsigned>(blocks < 65535 ? blocks : 65535);
}
}  // namespace

cudaError_t launch_row_costs(const RowView& v, const RowActions& a, f32* out, cudaStream_t s)
{
    if (!a.count)
        return cudaSuccess;
    k_row_costs<<<grid_of(a.count), k_block, 0, s>>>(v, a, out);
    return cudaGetLastError();
}

cudaError_t launch_pad_costs(const f32* cost, const i32* index, const u8* mask, u64 n, f32* out, cudaStream_t s)
{
    if (!n)
        return cudaSuccess;
    k_pad_costs<<<grid_of(n), k_block, 0, s>>>(cost, index, mask, n, out);
    return cudaGetLastError();
}
}  // namespace mymyr::cuda::costs
