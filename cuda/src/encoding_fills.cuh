#pragma once
// The launches of the fill kernels (encoding_kernels.hpp: LaneFills, StructuredFill, CustomFill). They take minutes of
// nvcc time per family, so that encoding_units.cmake generates one translation unit per family, kind of kernel and index
// type; the launches of encoding_launch.cuh only call them. Compiled by nvcc as C++23.

#include "encoding_lanes.cuh"

namespace mymyr::cuda::detail
{
namespace
{
template<KernelFamily Family, class I, u32 Lanes, bool RelationMajor, bool Live>
cudaError_t launch_fill_of(const EncodeParams& params, cudaStream_t stream)
{
    EncodeParams p = params;
    const u64 threads = p.graphs * Lanes;
    u64 shared = fill_shared_bytes(p.context.num_virtual, p.context.num_relations, Lanes, RelationMajor);
    if constexpr (Lanes == 1 && !RelationMajor)
    {
        // the relation table of fill_cell_arrays when it fits, else its per-cell form
        const u64 table = u64{k_block / k_warp} * p.context.num_relations * sizeof(u32);
        const KernelBytes required = query_fill_shared_required(p.context.num_virtual, p.context.num_relations, 1,
                                                                false, p.index64, Family);
        if (required.error != cudaSuccess)
            return required.error;
        p.relation_table = required.bytes + table <= k_shared_limit;
        if (p.relation_table)
            shared += table;
    }
    // the argument table of a relation-major batch is built by every block, and its offsets copy needs at least one
    // thread per cell round: a grid of the graphs' blocks is enough, the loop strides over the cells
    constexpr u32 plain = launch_rows<Family>(false, Live), layered = launch_rows<Family>(true);
    constexpr bool nodes = k_goal_nodes<Family>;
    if (!Live && p.layered)
        fill_kernel<I, Lanes, RelationMajor, false, layered, nodes><<<blocks_for(threads), k_block, shared, stream>>>(
            p);
    else
        fill_kernel<I, Lanes, RelationMajor, Live, plain, nodes><<<blocks_for(threads), k_block, shared, stream>>>(p);
    return cudaGetLastError();
}

template<KernelFamily Family, class I, bool Live>
cudaError_t launch_fill_lanes(const EncodeParams& p, u32 lanes, cudaStream_t stream)
{
    switch (lanes)
    {
    case 1:
        return p.relation_major ? launch_fill_of<Family, I, 1, true, Live>(p, stream)
                                : launch_fill_of<Family, I, 1, false, Live>(p, stream);
    case 8:
        return p.relation_major ? launch_fill_of<Family, I, 8, true, Live>(p, stream)
                                : launch_fill_of<Family, I, 8, false, Live>(p, stream);
    case 32:
        return p.relation_major ? launch_fill_of<Family, I, 32, true, Live>(p, stream)
                                : launch_fill_of<Family, I, 32, false, Live>(p, stream);
    default: return cudaErrorInvalidValue;
    }
}

template<class I, u32 Lanes, bool Relation, KernelFamily Family> u64 lane_fill_static()
{
    constexpr bool nodes = k_goal_nodes<Family>;
    static const u64 bytes =
        std::max({static_shared(fill_kernel<I, Lanes, Relation, false, launch_rows<Family>(false), nodes>),
                  static_shared(fill_kernel<I, Lanes, Relation, false, launch_rows<Family>(true), nodes>),
                  static_shared(fill_kernel<I, Lanes, Relation, true, launch_rows<Family>(false, true), nodes>)});
    return bytes;
}
}  // namespace

template<KernelFamily Family, class I>
cudaError_t LaneFills<Family, I>::launch(const EncodeParams& p, u32 lanes, bool live, cudaStream_t stream)
{
    return live ? launch_fill_lanes<Family, I, true>(p, lanes, stream)
                : launch_fill_lanes<Family, I, false>(p, lanes, stream);
}

template<KernelFamily Family, class I>
u64 LaneFills<Family, I>::static_bytes(u32 lanes, bool relation_major)
{
    const auto of = [&]<u32 Lanes>()
    { return relation_major ? lane_fill_static<I, Lanes, true, Family>() : lane_fill_static<I, Lanes, false, Family>(); };
    return lanes == 1   ? of.template operator()<1>()
           : lanes == 8 ? of.template operator()<8>()
                        : of.template operator()<32>();
}

template<KernelFamily Family, class I>
cudaError_t StructuredFill<Family, I>::launch(const EncodeParams& p, u32 blocks, u64 shared, cudaStream_t stream)
{
    structured_fill_kernel<I, Family><<<blocks, k_block, shared, stream>>>(p);
    return cudaGetLastError();
}

template<KernelFamily Family, class I>
u64 StructuredFill<Family, I>::static_bytes()
{
    static const u64 bytes = static_shared(structured_fill_kernel<I, Family>);
    return bytes;
}

template<KernelFamily Family, class I>
cudaError_t CustomFill<Family, I>::launch(const EncodeParams& p, const BlockOf<Family>& block, u32 lanes, u32 blocks,
                                          u64 shared, cudaStream_t stream)
{
    if (lanes == 1)
        custom_fill_kernel<I, 1, Family><<<blocks, k_block, shared, stream>>>(p, block);
    else if constexpr (Family == KernelFamily::Links)
        return cudaErrorInvalidValue;
    else if (lanes == k_custom_lanes)
        custom_fill_kernel<I, k_custom_lanes, Family><<<blocks, k_block, shared, stream>>>(p, block);
    else
        custom_fill_kernel<I, k_warp, Family><<<blocks, k_block, shared, stream>>>(p, block);
    return cudaGetLastError();
}

template<KernelFamily Family, class I>
u64 CustomFill<Family, I>::static_bytes()
{
    if constexpr (Family == KernelFamily::Links)
        return static_shared(custom_fill_kernel<I, 1, Family>);
    else
        return std::max({static_shared(custom_fill_kernel<I, 1, Family>),
                         static_shared(custom_fill_kernel<I, k_custom_lanes, Family>),
                         static_shared(custom_fill_kernel<I, k_warp, Family>)});
}
}  // namespace mymyr::cuda::detail
