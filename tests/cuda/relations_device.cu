// The routines of relation definitions (mymyr/encoding/detail/relations.hpp) compiled for the device: a kernel with the
// host executor's per-graph steps (the checks of the inputs, the counts and bounds of the custom cells, and the fill of
// a graph with its collections), instantiated for both index types, plain and layered cell lists, and both layouts.
// The CUDA build of the tests compiles it; no test launches it.

#include "mymyr/encoding/detail/relations.hpp"

namespace mymyr::test::relations_device
{
namespace ed = encoding::detail;

/// Where graph g of the batch starts: its first tuple, argument, entity, target and history step.
struct GraphBases
{
    u64 tuple, arg, entity, target, history;
};

/// The arguments of relations_kernel, one entry per graph where an array is per graph.
template<class I>
struct RelationsArgs
{
    const ed::InstanceView* views;
    const ed::RowInput* rows;
    const u32* instances;
    const GraphBases* bases;
    const ed::GraphTotals* totals;
    ed::SpecCall call;
    ed::GraphOut<I> out;
    const ed::CollectionOut<I>* collections;
    u64 graphs;
    u64* positions;        // [G, collections]
    u64* collection_base;  // [G, collections]
    u32* virtual_scratch;  // [G, virtual_stride]
    u64 virtual_stride;
    const u32* native_counts;  // [G, native_stride]
    u64 native_stride;
    u32* custom_counts;  // [G, custom_stride]
    u64 custom_stride;
    u64* bounds;  // [G]: the bound of the graph's custom tuples
    u32* faults;  // [G]: 1 + the first input with a fault, 0 for none
};

template<class I, bool Layered, bool RelationMajor>
__global__ void relations_kernel(RelationsArgs<I> p)
{
    const u64 g = u64{blockIdx.x} * blockDim.x + threadIdx.x;
    if (g >= p.graphs)
        return;
    const ed::InstanceView& v = p.views[g];
    const ed::RowInput& in = p.rows[g];
    const u32 instance = p.instances[g];
    for (u32 k = 0; k < p.call.num_inputs; ++k)
    {
        u64 row = 0;
        u32 column = 0;
        if (ed::input_fault(p.call.inputs[k], v, g, row, column) != ed::InputFault::Valid)
        {
            p.faults[g] = k + 1;
            return;
        }
    }
    p.faults[g] = 0;
    u32* custom_counts = p.custom_counts + g * p.custom_stride;
    const ed::CustomTotals sizes = ed::count_custom_cells(p.call, instance, in, g, custom_counts);
    const ed::CustomCells cells = ed::custom_cells(p.call.custom, instance);
    u64 bound = 0;
    for (u32 i = 0; i < cells.count; ++i)
        bound += ed::custom_cell_bound(cells.cells[i], p.call.inputs);
    p.bounds[g] = bound < sizes.tuples ? sizes.tuples : bound;
    const GraphBases& b = p.bases[g];
    const u64 C = p.call.num_collections;
    ed::fill_graph_custom<I, Layered, RelationMajor>(
        v, in, p.call, instance, g, b.tuple, b.arg, b.entity, p.totals[g], p.out, p.collections, p.positions + g * C,
        p.collection_base + g * C, b.target, p.virtual_scratch + g * p.virtual_stride,
        p.native_counts + g * p.native_stride, custom_counts, b.history);
}

template __global__ void relations_kernel<i32, false, false>(RelationsArgs<i32>);
template __global__ void relations_kernel<i32, false, true>(RelationsArgs<i32>);
template __global__ void relations_kernel<i32, true, false>(RelationsArgs<i32>);
template __global__ void relations_kernel<i32, true, true>(RelationsArgs<i32>);
template __global__ void relations_kernel<i64, false, false>(RelationsArgs<i64>);
template __global__ void relations_kernel<i64, false, true>(RelationsArgs<i64>);
template __global__ void relations_kernel<i64, true, false>(RelationsArgs<i64>);
template __global__ void relations_kernel<i64, true, true>(RelationsArgs<i64>);
}  // namespace mymyr::test::relations_device
