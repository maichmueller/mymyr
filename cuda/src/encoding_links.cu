// The launches and count kernels of the definitions whose rows refer to each other, and of any definition over ragged rows
// (encoding/detail/row_links.hpp): the custom kernels of encoding_launch.cuh over a LinkBlock, one lane per graph, since
// a graph's tables are filled in order. Beside them the kernels that such a launch needs before its count: the check of
// the offsets that place the tables, and the instances of the rows whose derived words are evaluated. Compiled by nvcc
// as C++23.

#include "kernel_library.hpp"
#include "encoding_launch.cuh"

namespace mymyr::cuda::detail
{
template cudaError_t EncodeKernels<KernelFamily::Links>::counts(const EncodeParams&, const LaunchShape&, cudaStream_t,
                                                                const Definition&);
template cudaError_t EncodeKernels<KernelFamily::Links>::fills(const EncodeParams&, const LaunchShape&, cudaStream_t,
                                                               const Definition&);
template u64 EncodeKernels<KernelFamily::Links>::custom_count_static();
template u64 EncodeKernels<KernelFamily::Links>::custom_fill_static(bool);

namespace
{
/// Whether graph g has a slice of `rows` rows by `offsets`.
__device__ bool slice_valid(const i32* offsets, u64 g, u64 rows)
{
    return offsets[g] >= 0 && offsets[g + 1] >= offsets[g] && u64(offsets[g + 1]) <= rows;
}

__global__ void check_offsets_kernel(const EncodeParams params, const __grid_constant__ LinkBlock c)
{
    const EncodeParams p = live_params(params);
    const u64 g = u64(blockIdx.x) * k_block + threadIdx.x;
    if (g >= p.graphs)
        return;
    bool valid = !p.actions.offsets || slice_valid(p.actions.offsets, g, p.actions.capacity);
    const ed::CustomView& d = c.fixed.custom;
    const ed::NodeTables tables = ed::node_tables(d);
    const u64* word = c.word;
    for (u32 k = 0; k < d.num_inputs; ++k)
    {
        const u32* row = d.inputs + u64{k} * ed::k_input_columns;
        if (row[ed::k_input_kind] == ed::k_input_words)
        {
            word += k_link_words_input;
            continue;
        }
        const auto* offsets = reinterpret_cast<const i32*>(word[3]);
        valid = valid && (!offsets || slice_valid(offsets, g, word[4]));
        word += k_link_rows;
        const ed::LinkColumn* columns = tables.columns(k);
        for (u32 f = 0; f < row[ed::k_input_fields]; ++f)
            word += link_column_words(columns[f].type);
    }
    if (!valid)
        atomicOr(p.flags, 1u);
}

__global__ void row_instances_kernel(const EncodeParams params, const RowInstances rows, i32* ids)
{
    const EncodeParams p = live_params(params);
    const u64 g = u64(blockIdx.x) * k_block + threadIdx.x;
    if (g >= p.graphs)
        return;
    const u64 source = p.row_start ? (*p.row_start % p.row_capacity + g) % p.row_capacity : g;
    const i32 id = p.task_ids ? p.task_ids[source] : 0;
    const i32* offsets = rows.expansion ? p.actions.offsets : rows.offsets;
    if (offsets)
    {
        if (slice_valid(offsets, g, rows.extent))
            for (i32 r = offsets[g]; r < offsets[g + 1]; ++r)
                ids[r] = id;
        return;
    }
    const u64 count = u64(i64(rows.count[source])), head = rows.head ? u64(i64(rows.head[source])) : 0;
    if (count > rows.extent || (count != 0 && head >= rows.extent))
        return;
    for (u64 r = 0; r < count; ++r)
        ids[source * rows.extent + (head + r) % rows.extent] = id;
}
}  // namespace

cudaError_t launch_check_offsets(const EncodeParams& p, const LinkBlock& links, cudaStream_t stream)
{
    return kernel_launch([&]() -> cudaError_t
    {
        check_offsets_kernel<<<std::max<u32>(1, blocks_for(p.graphs)), k_block, 0, stream>>>(p, links);
        return cudaGetLastError();
    });
}

cudaError_t launch_row_instances(const EncodeParams& p, const RowInstances& rows, u64 total, i32* ids,
                                 cudaStream_t stream)
{
    return kernel_launch([&]() -> cudaError_t
    {
        const cudaError_t error = cudaMemsetAsync(ids, 0xff, total * sizeof(i32), stream);
        if (error != cudaSuccess)
            return error;
        row_instances_kernel<<<std::max<u32>(1, blocks_for(p.graphs)), k_block, 0, stream>>>(p, rows, ids);
        return cudaGetLastError();
    });
}
}  // namespace mymyr::cuda::detail
