#pragma once
// The launches of the relational encoder (encoding_kernels.hpp: EncodeKernels), with the count kernels. The fill kernels
// are compiled in units of their own (encoding_fills.cuh). encoding.cu compiles the launches of the contexts without
// goal nodes, encoding_goal_nodes.cu those with them and encoding_previous.cu those with previous states (KernelFamily).
// Compiled by nvcc as C++23.

#include "encoding_lanes.cuh"

namespace mymyr::cuda::detail
{
namespace
{
template<KernelFamily Family, u32 Lanes, bool Live>
cudaError_t launch_count(const EncodeParams& p, cudaStream_t stream)
{
    const u64 shared = count_shared_bytes(p.context.num_virtual, Lanes);
    constexpr u32 plain = launch_rows<Family>(false, Live), layered = launch_rows<Family>(true);
    constexpr bool nodes = k_goal_nodes<Family>;
    if (!Live && p.layered)
        count_kernel<Lanes, false, layered, nodes><<<blocks_for(p.graphs * Lanes), k_block, shared, stream>>>(p);
    else
        count_kernel<Lanes, Live, plain, nodes><<<blocks_for(p.graphs * Lanes), k_block, shared, stream>>>(p);
    return cudaPeekAtLastError();
}

/// The lanes per graph of the action and horizon kernels: one, else the fewest of 4, 8 and 32 for which a block's
/// predicate scratch (one graph per that many lanes), with `fixed` bytes besides, fits the shared memory of a block.
u32 structured_lanes_for(const EncodeParams& p, u64 fixed)
{
    for (const u32 lanes : {1u, 4u, 8u, 32u})
        if (fixed + count_shared_bytes(p.context.num_virtual, lanes) <= k_shared_limit)
            return lanes;
    return k_warp;
}

template<u32 Lanes, KernelFamily Family> u64 count_static_of()
{
    constexpr bool nodes = k_goal_nodes<Family>;
    return std::max({static_shared(count_kernel<Lanes, false, launch_rows<Family>(false), nodes>),
                     static_shared(count_kernel<Lanes, false, launch_rows<Family>(true), nodes>),
                     static_shared(count_kernel<Lanes, true, launch_rows<Family>(false, true), nodes>)});
}

/// Whether a launch runs the structured kernels: a custom launch, expansion rows, a horizon, or a live launch with
/// subgoal layers or history.
bool runs_structured(const EncodeParams& p, bool live, const Definition& custom)
{
    return bool(custom) || p.actions.offsets || p.horizon_mode || (live && (p.layered || p.history_at));
}

/// The scan of the whole totals.
cudaError_t scan_totals(const EncodeParams& p, const LaunchShape& shape, cudaStream_t stream)
{
    size_t temp_bytes = shape.scan_temp_bytes;
    return p.wide ? cub::DeviceScan::InclusiveSum(shape.scan_temp, temp_bytes, static_cast<u64*>(p.totals),
                                                  scan_size(shape.scan_length), stream)
                  : cub::DeviceScan::InclusiveSum(shape.scan_temp, temp_bytes, static_cast<u32*>(p.totals),
                                                  scan_size(shape.scan_length), stream);
}

/// The block of the definition `custom` that the kernels of `Family` read.
template<KernelFamily Family>
const BlockOf<Family>& block_of(const Definition& custom)
{
    if constexpr (Family == KernelFamily::Links)
        return *custom.links;
    else
        return *custom.plain;
}

/// The structured count kernels (`custom` non-null: their blocks build the views of the definition's inputs first) and
/// the scan, after the clear.
template<KernelFamily Family, bool Live>
cudaError_t launch_structured_counts(const EncodeParams& p, const LaunchShape& shape, cudaStream_t stream,
                                     const Definition& custom)
{
    if constexpr (Live)
    {
        // Structured rows use an inclusive scan with zeros outside the live totals.
        const cudaError_t error = cudaMemsetAsync(p.totals, 0, shape.scan_length * (p.wide ? 8 : 4), stream);
        if (error != cudaSuccess)
            return error;
    }
    EncodeParams q = p;
    const u64 views = custom.shared_bytes();
    q.structured_lanes = structured_lanes_for(p, views);
    const u32 blocks = std::max<u32>(1, blocks_for(p.graphs * q.structured_lanes));
    const u64 shared = views + count_shared_bytes(p.context.num_virtual, q.structured_lanes);
    if (custom)
    {
        if constexpr (has_custom_kernels(Family))
            custom_count_kernel<Family><<<blocks, k_block, shared, stream>>>(q, block_of<Family>(custom));
        else
            return cudaErrorInvalidValue;
    }
    else if constexpr (writes_node_sets(Family))
        return cudaErrorInvalidValue;
    else
        structured_count_kernel<Family><<<blocks, k_block, shared, stream>>>(q);
    const cudaError_t error = cudaPeekAtLastError();
    return error != cudaSuccess ? error : scan_totals(p, shape, stream);
}

/// The clear, the count kernel and the scan: what both the whole encoding and the counting alone start with.
template<KernelFamily Family, bool Live>
cudaError_t launch_counts(const EncodeParams& p, const LaunchShape& shape, cudaStream_t stream,
                          const Definition& custom)
{
    cudaError_t error = shape.cleared ? cudaSuccess : launch_clear(shape, stream);
    if (error != cudaSuccess)
        return error;
    if (!has_lane_kernels(Family) || runs_structured(p, Live, custom))
        return launch_structured_counts<Family, Live>(p, shape, stream, custom);
    if constexpr (has_lane_kernels(Family))
    {
        bool first = true;
        for (u32 kind = 0; kind < 3; ++kind)
        {
            if (!(shape.fill_mask & (1u << kind)))
                continue;
            EncodeParams row = p;
            row.classify = (shape.fill_mask & (shape.fill_mask - 1)) != 0;
            row.fill_class = k_fill_classes[kind];
            row.first_class = first;
            first = false;
            switch (shape.lanes)
            {
            case 4: error = launch_count<Family, 4, Live>(row, stream); break;
            case 8: error = launch_count<Family, 8, Live>(row, stream); break;
            case 32: error = launch_count<Family, 32, Live>(row, stream); break;
            default: return cudaErrorInvalidValue;
            }
            if (error != cudaSuccess)
                return error;
        }
        if constexpr (Live)
        {
            const live_scan::State st = live_scan::state_at(static_cast<u64*>(p.scan_state), p.scan_tiles, 1, 0);
            if (p.wide)
                return live_scan::launch(LiveTotals<u64>{static_cast<u64*>(p.totals), p.graphs_device, p.graphs,
                                                         p.context.num_relations, p.relation_major, p.numeric_at != 0},
                                         shape.scan_length - 1, static_cast<u64*>(p.totals), st, stream);
            return live_scan::launch(LiveTotals<u32>{static_cast<u32*>(p.totals), p.graphs_device, p.graphs,
                                                     p.context.num_relations, p.relation_major, p.numeric_at != 0},
                                     shape.scan_length - 1, static_cast<u32*>(p.totals), st, stream);
        }
    }
    return scan_totals(p, shape, stream);
}

/// The structured fill kernels, a custom launch's (`custom` non-null) or the others'.
template<KernelFamily Family>
cudaError_t launch_structured_fills(const EncodeParams& p, const LaunchShape& shape, cudaStream_t stream,
                                    const Definition& custom)
{
    if ((writes_node_sets(Family) && !custom) || (custom && !has_custom_kernels(Family)))
        return cudaErrorInvalidValue;
    EncodeParams q = p;
    const u64 table = p.relation_major ? align8(u64{p.context.num_relations} * 8) : 0;
    const u64 views = custom.shared_bytes();
    u64 fixed = 0;
    if (custom)
    {
        if constexpr (has_custom_kernels(Family))
            fixed = EncodeKernels<Family>::custom_fill_static(p.index64);
    }
    else if constexpr (!writes_node_sets(Family))
        fixed = p.index64 ? StructuredFill<Family, i64>::static_bytes() : StructuredFill<Family, i32>::static_bytes();
    q.structured_lanes = structured_lanes_for(p, views + table + fixed);
    // a custom graph is written by its first lane (the others space the graphs for their scratch), or by a group
    // of its lanes, at least k_custom_lanes of them; a graph with expansion rows, or with links, by one lane
    const bool group = Family != KernelFamily::Links && custom && shape.custom_lanes > 1 && !p.actions.offsets;
    if (group)
        q.structured_lanes = q.structured_lanes > k_custom_lanes ? k_warp : k_custom_lanes;
    const u32 blocks = std::max<u32>(1, blocks_for(p.graphs * q.structured_lanes));
    const u64 shared = views + fill_shared_bytes(p.context.num_virtual, p.context.num_relations,
                                                 q.structured_lanes, p.relation_major);
    if (custom)
    {
        if constexpr (has_custom_kernels(Family))
        {
            const auto& block = block_of<Family>(custom);
            const u32 lanes = group ? q.structured_lanes : 1;
            return p.index64 ? CustomFill<Family, i64>::launch(q, block, lanes, blocks, shared, stream)
                             : CustomFill<Family, i32>::launch(q, block, lanes, blocks, shared, stream);
        }
    }
    else if constexpr (!writes_node_sets(Family))
        return p.index64 ? StructuredFill<Family, i64>::launch(q, blocks, shared, stream)
                         : StructuredFill<Family, i32>::launch(q, blocks, shared, stream);
    return cudaErrorInvalidValue;
}

template<KernelFamily Family, bool Live>
cudaError_t launch_fills(const EncodeParams& p, const LaunchShape& shape, cudaStream_t stream,
                         const Definition& custom)
{
    if (!has_lane_kernels(Family) || runs_structured(p, Live, custom))
        return launch_structured_fills<Family>(p, shape, stream, custom);
    if constexpr (has_lane_kernels(Family))
    {
        bool first = true;
        for (u32 kind = 0; kind < 3; ++kind)
        {
            if (!(shape.fill_mask & (1u << kind)))
                continue;
            EncodeParams row = p;
            row.classify = (shape.fill_mask & (shape.fill_mask - 1)) != 0;
            row.fill_class = k_fill_classes[kind];
            row.first_class = first;
            first = false;
            const cudaError_t error = p.index64 ? LaneFills<Family, i64>::launch(row, row.fill_class, Live, stream)
                                                : LaneFills<Family, i32>::launch(row, row.fill_class, Live, stream);
            if (error != cudaSuccess)
                return error;
        }
    }
    return cudaSuccess;
}
}  // namespace

template<KernelFamily Family>
cudaError_t EncodeKernels<Family>::counts(const EncodeParams& p, const LaunchShape& shape, cudaStream_t stream,
                                         const Definition& custom)
{
    return shape.live ? launch_counts<Family, true>(p, shape, stream, custom)
                      : launch_counts<Family, false>(p, shape, stream, custom);
}

template<KernelFamily Family>
cudaError_t EncodeKernels<Family>::fills(const EncodeParams& p, const LaunchShape& shape, cudaStream_t stream,
                                        const Definition& custom)
{
    return shape.live ? launch_fills<Family, true>(p, shape, stream, custom)
                      : launch_fills<Family, false>(p, shape, stream, custom);
}

template<KernelFamily Family>
u64 EncodeKernels<Family>::count_static(u32 lanes)
{
    static const u64 a = count_static_of<4, Family>(), b = count_static_of<8, Family>(),
                     c = count_static_of<32, Family>();
    return lanes == 4 ? a : lanes == 8 ? b : c;
}

template<KernelFamily Family>
u64 EncodeKernels<Family>::fill_static(u32 lanes, bool relation_major, bool index64)
{
    return index64 ? LaneFills<Family, i64>::static_bytes(lanes, relation_major)
                   : LaneFills<Family, i32>::static_bytes(lanes, relation_major);
}

template<KernelFamily Family>
u64 EncodeKernels<Family>::custom_count_static()
{
    static const u64 bytes = static_shared(custom_count_kernel<Family>);
    return bytes;
}

template<KernelFamily Family>
u64 EncodeKernels<Family>::custom_fill_static(bool index64)
{
    static const u64 wide = CustomFill<Family, i64>::static_bytes(), narrow = CustomFill<Family, i32>::static_bytes();
    return index64 ? wide : narrow;
}
}  // namespace mymyr::cuda::detail
