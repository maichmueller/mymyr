// The kernels of the relational encoder (include/mymyr/cuda/encoding.hpp, encoding_kernels.hpp): the launches and count
// kernels of the contexts without goal nodes that relations share (encoding_launch.cuh), and the kernels and launches
// that every context has. Compiled by nvcc as C++23.

#include "kernel_library.hpp"
#include "encoding_launch.cuh"

namespace mymyr::cuda::detail
{
template struct EncodeKernels<KernelFamily::Cells>;
extern template struct EncodeKernels<KernelFamily::Nodes>;         // encoding_goal_nodes.cu
extern template struct EncodeKernels<KernelFamily::Previous>;      // encoding_previous.cu
extern template struct EncodeKernels<KernelFamily::Sets>;          // encoding_sets.cu
extern template struct EncodeKernels<KernelFamily::PreviousSets>;  // encoding_previous_sets.cu
extern template struct EncodeKernels<KernelFamily::Links>;         // encoding_links.cu
extern template struct EncodeKernels<KernelFamily::HorizonNodes>;  // encoding_horizon_nodes.cu

namespace
{
/// Whether an instance occurs in the logical rows, including a circular live view.
__device__ bool static_instance_present(const EncodeParams& p, u32 instance)
{
    for (u64 g = 0; g < p.graphs; ++g)
    {
        const u64 row = p.row_start ? (*p.row_start + g) % p.row_capacity : g;
        const i32 id = p.task_ids ? p.task_ids[row] : 0;
        if (id == static_cast<i32>(instance))
            return true;
    }
    return false;
}

/// One ordered pass selects distinct instances without reading task ids on the host. Its work is O(I * G).
__global__ void count_statics_kernel(EncodeParams p)
{
    p = live_params(p);
    enc::StaticSizes sizes{};
    for (u32 i = 0; i < p.context.num_instances; ++i)
        if (static_instance_present(p, i))
        {
            const auto t = ed::static_block_totals(ed::instance_view(p.context, i));
            ++sizes.instances;
            sizes.tuples += t.tuples;
            sizes.args += t.args;
        }
    *p.static_totals = sizes;
    *p.static_sizes = sizes;
}

template<class I>
__global__ void fill_statics_kernel(EncodeParams p)
{
    p = live_params(p);
    const auto sizes = *p.static_totals;
    *p.static_sizes = sizes;
    const bool overflow = p.sizes->overflow != 0;
    const auto& a = p.out;
    auto* offsets = static_cast<I*>(a.static_offsets);
    auto* arg_offsets = static_cast<I*>(a.static_arg_offsets);
    auto* args = static_cast<I*>(a.static_args);
    const u64 relations = p.context.num_static;
    if (overflow)
    {
        if (p.zero_unused)
        {
            for (u64 b = 0; b < p.static_capacities.instances; ++b) a.static_task_ids[b] = 0;
            for (u64 s = 0; s <= p.static_capacities.instances * relations; ++s)
                offsets[s] = arg_offsets[s] = 0;
            for (u64 j = 0; j < p.static_capacities.args; ++j) args[j] = 0;
            for (u64 s = 0; s < relations; ++s) static_cast<I*>(a.static_relations)[s] = 0;
        }
        return;
    }
    u64 block = 0, tuples = 0, positions = 0;
    for (u32 i = 0; i < p.context.num_instances; ++i)
        if (static_instance_present(p, i))
        {
            const auto v = ed::instance_view(p.context, i);
            a.static_task_ids[block] = static_cast<i32>(i);
            ed::fill_static_block<I>(v, p.context.static_relations, p.context.num_static, block * relations,
                                     tuples, positions, offsets, arg_offsets, args);
            const auto t = ed::static_block_totals(v);
            tuples += t.tuples;
            positions += t.args;
            ++block;
        }
    offsets[block * relations] = static_cast<I>(tuples);
    arg_offsets[block * relations] = static_cast<I>(positions);
    for (u64 s = 0; s < relations; ++s)
        static_cast<I*>(a.static_relations)[s] = static_cast<I>(p.context.static_relations[s]);
    if (p.zero_unused)
    {
        for (u64 b = block; b < p.static_capacities.instances; ++b) a.static_task_ids[b] = 0;
        for (u64 s = block * relations + 1; s <= p.static_capacities.instances * relations; ++s)
        {
            offsets[s] = static_cast<I>(tuples);
            arg_offsets[s] = static_cast<I>(positions);
        }
        for (u64 j = sizes.args; j < p.static_capacities.args; ++j) args[j] = 0;
    }
}

/// One block writes the sizes of a counted batch: the second half of the counting, for a caller that sizes its outputs
/// by them.
template<bool RelationMajor, bool Live>
__device__ __forceinline__ void write_sizes(const EncodeParams& p)
{
    extern __shared__ __align__(8) unsigned char shared_bytes[];
    const Totals totals{p.totals, p.wide};
    u64 base = 0;
    const enc::FlatSizes sizes = batch_sizes<RelationMajor, Live>(p, totals, reinterpret_cast<u64*>(shared_bytes), base);
    if (threadIdx.x == 0)
    {
        *p.sizes = sizes;
        if (p.numeric_size)
            *p.numeric_size = p.numeric_at ? totals.get(p.numeric_at + p.graphs) - totals.get(p.numeric_at) : 0;
        if constexpr (Live)
            if (p.output_graphs)
                *p.output_graphs = p.graphs;
    }
}

template<bool RelationMajor, bool Live>
__global__ void __launch_bounds__(k_block) sizes_kernel(const EncodeParams p)
{
    if constexpr (Live)
        write_sizes<RelationMajor, true>(live_params(p));
    else
        write_sizes<RelationMajor, false>(p);
}

/// The sizes of a counted custom launch (launch_count_sizes): its FlatSizes and the entities of its collections.
template<bool RelationMajor, class Block>
__global__ void __launch_bounds__(k_block) custom_sizes_kernel(const EncodeParams params,
                                                               const __grid_constant__ Block c)
{
    extern __shared__ __align__(8) unsigned char shared_bytes[];
    const EncodeParams p = live_params(params);
    const Totals totals{p.totals, p.wide};
    u64 base = 0;
    enc::FlatSizes sizes = batch_sizes<RelationMajor, true>(p, totals, reinterpret_cast<u64*>(shared_bytes), base);
    u64 words[k_custom_collections];
    collection_sizes(p, c.fixed, totals, collection_rows(p, c.fixed), sizes, words);
    if (threadIdx.x == 0)
    {
        *p.sizes = sizes;
        for (u32 k = 0; k < c.fixed.custom.num_collections && !c.fixed.declared; ++k)
            reinterpret_cast<u64*>(p.sizes)[6 + k] = words[k];
        if (p.output_graphs)
            *p.output_graphs = p.graphs;
    }
}

/// zero_unused of the history arrays, after the fill has written the sizes: a launch of its own, so that the fills of
/// batches without history arrays carry no code for them.
template<class I>
__global__ void __launch_bounds__(k_block) zero_history_kernel(const EncodeParams p)
{
    const enc::FlatSizes sizes = *p.sizes;
    const bool overflow = sizes.overflow != 0;
    zero_tail(static_cast<I*>(p.out.history_entity), overflow ? 0 : sizes.history, p.capacities.history);
    zero_tail(p.out.history_dt, overflow ? 0 : sizes.history, p.capacities.history);
    if (overflow)
        zero_tail(static_cast<I*>(p.out.history_offsets), 0, p.capacities.graphs + 1);
}

__global__ void horizon_instances_kernel(const EncodeParams p, i32* ids)
{
    const u64 g = u64(blockIdx.x) * k_block + threadIdx.x;
    if (g == 0)
    {
        const i32 count = p.horizon.node_offsets[p.graphs];
        const bool valid = count >= 0 && u64(count) <= p.horizon.nodes;
        *reinterpret_cast<u64*>(p.action_storage) = valid ? u64(count) : 0;
        if (!valid)
            atomicOr(p.flags, 1u);
    }
    if (g >= p.graphs)
        return;
    const i32 first = p.horizon.node_offsets[g], last = p.horizon.node_offsets[g + 1];
    if (first < 0 || last <= first || u64(last) > p.horizon.nodes)
        return;
    const i32 id = p.task_ids ? p.task_ids[g] : 0;
    for (i32 n = first; n < last; ++n)
        ids[n] = id;
}

u64 live_scan_bytes(u64 length) { return live_scan::buffer_words(live_scan::tiles_for(length - 1), 1) * sizeof(u64); }
}  // namespace

u64 live_scan_tiles(u64 length) { return live_scan::tiles_for(length ? length - 1 : 0); }

KernelBytes query_totals_scan_temp_bytes(u64 length, bool wide) noexcept
{
    return kernel_bytes(
        [&]() -> u64
        {
            size_t bytes = 0;
            require(wide ? cub::DeviceScan::InclusiveSum(nullptr, bytes, static_cast<u64*>(nullptr), scan_size(length))
                         : cub::DeviceScan::InclusiveSum(nullptr, bytes, static_cast<u32*>(nullptr), scan_size(length)),
                    "cub::DeviceScan::InclusiveSum (encoding scratch)");
            return std::max<u64>(bytes, length ? live_scan_bytes(length) : 0);
        });
}

u64 count_shared_bytes(u32 virtual_nodes, u32 lanes)
{
    return u64{k_block / lanes} * virtual_nodes * sizeof(u32);
}

u64 custom_shared_bytes(u32 inputs, u32 input_fields, u32 collections, u32 collection_fields, bool links)
{
    static_assert(sizeof(ed::InputView) % 8 == 0 && sizeof(ed::CollectionView) % 8 == 0 &&
                  sizeof(ed::CollectionOut<i32>) == sizeof(ed::CollectionOut<i64>));
    return u64{inputs} * sizeof(ed::InputView) +
           u64{collections} * (sizeof(ed::CollectionView) + sizeof(ed::CollectionOut<i64>)) +
           (links ? u64{input_fields} * sizeof(enc::StateColumn) : 0) +
           (u64{input_fields} + collection_fields) * sizeof(void*);
}

u64 fill_shared_bytes(u32 virtual_nodes, u32 relations, u32 lanes, bool relation_major)
{
    const u64 graphs_in_flight = k_block / lanes;
    return (relation_major ? align8(u64{relations} * 8) : 0) + graphs_in_flight * virtual_nodes * sizeof(u32);
}

namespace
{
/// `call` with the kernels of `family`; the custom kernels are the only ones of a family with node sets.
template<class Call>
auto with_kernels(KernelFamily family, Call&& call)
{
    switch (family)
    {
    case KernelFamily::Sets: return call(EncodeKernels<KernelFamily::Sets>{});
    case KernelFamily::PreviousSets: return call(EncodeKernels<KernelFamily::PreviousSets>{});
    case KernelFamily::Links: return call(EncodeKernels<KernelFamily::Links>{});
    case KernelFamily::Nodes: return call(EncodeKernels<KernelFamily::Nodes>{});
    case KernelFamily::Previous: return call(EncodeKernels<KernelFamily::Previous>{});
    default: return call(EncodeKernels<KernelFamily::Cells>{});
    }
}
/// `call` with the kernels of `family` for a launch without a definition.
template<class Call>
auto with_plain_kernels(KernelFamily family, Call&& call)
{
    switch (family)
    {
    case KernelFamily::Nodes: return call(EncodeKernels<KernelFamily::Nodes>{});
    case KernelFamily::Previous: return call(EncodeKernels<KernelFamily::Previous>{});
    default: return call(EncodeKernels<KernelFamily::Cells>{});
    }
}
/// `call` with the kernels of a launch.
template<class Call>
auto with_launch_kernels(const EncodeParams& p, const Definition& custom, Call&& call)
{
    if (p.horizon_mode && p.context.goal_nodes)
        return call(EncodeKernels<KernelFamily::HorizonNodes>{});
    return with_kernels(kernel_family(p.context, custom.custom(), custom.links != nullptr), call);
}
}  // namespace

KernelBytes query_count_shared_required(u32 virtual_nodes, u32 lanes, KernelFamily family) noexcept
{
    return kernel_bytes(
        [&]() -> u64
        {
            return count_shared_bytes(virtual_nodes, lanes) +
                   with_plain_kernels(family, [&](auto kernels) { return kernels.count_static(lanes); });
        });
}

KernelBytes query_fill_shared_required(u32 virtual_nodes, u32 relations, u32 lanes, bool relation_major, bool index64,
                                       KernelFamily family) noexcept
{
    return kernel_bytes(
        [&]() -> u64
        {
            return fill_shared_bytes(virtual_nodes, relations, lanes, relation_major) +
                   with_plain_kernels(
                       family, [&](auto kernels) { return kernels.fill_static(lanes, relation_major, index64); });
        });
}

KernelBytes query_custom_launch_fits(u32 virtual_nodes, u32 relations, bool relation_major, bool index64, u64 views,
                                     KernelFamily family) noexcept
{
    return kernel_bytes(
        [&]() -> u64
        {
            // the fewest graphs per block: a warp per graph
            const u64 predicates = count_shared_bytes(virtual_nodes, k_warp);
            const u64 count = views + predicates +
                              with_kernels(family, [](auto kernels) { return kernels.custom_count_static(); });
            const u64 fill = views + (relation_major ? align8(u64{relations} * 8) : 0) + predicates +
                             with_kernels(family, [&](auto kernels) { return kernels.custom_fill_static(index64); });
            return count <= k_shared_limit && fill <= k_shared_limit;
        });
}

cudaError_t launch_horizon_instances(const EncodeParams& p, i32* instances, cudaStream_t stream)
{
    return kernel_launch([&]() -> cudaError_t
    {
        cudaError_t error = cudaMemsetAsync(instances, 0xff, p.horizon.nodes * sizeof(i32), stream);
        if (error != cudaSuccess)
            return error;
        horizon_instances_kernel<<<std::max<u32>(1, blocks_for(p.graphs)), k_block, 0, stream>>>(p, instances);
        return cudaGetLastError();
    });
}

cudaError_t launch_clear(const LaunchShape& shape, cudaStream_t stream)
{
    return cudaMemsetAsync(shape.zero_begin, 0, shape.zero_bytes, stream);
}

namespace
{
/// The clear, the count kernel and the scan, by the kernels of the context.
cudaError_t launch_counts(const EncodeParams& p, const LaunchShape& shape, cudaStream_t stream,
                          const Definition& custom)
{
    return with_launch_kernels(p, custom, [&](auto kernels) { return kernels.counts(p, shape, stream, custom); });
}
}  // namespace

cudaError_t launch_encode(const EncodeParams& p, const LaunchShape& shape, cudaStream_t stream,
                          const Definition& custom)
{
    return kernel_launch([&]() -> cudaError_t
    {
        const cudaError_t error = launch_counts(p, shape, stream, custom);
        if (error != cudaSuccess)
            return error;
        if (p.shared_statics)
        {
            count_statics_kernel<<<1, 1, 0, stream>>>(p);
            if (const auto e = cudaGetLastError(); e != cudaSuccess) return e;
        }
        return launch_fill(p, shape, stream, custom);
    });
}

cudaError_t launch_count_sizes(const EncodeParams& p, const LaunchShape& shape, cudaStream_t stream,
                               const Definition& custom)
{
    return kernel_launch([&]() -> cudaError_t
    {
        const cudaError_t error = launch_counts(p, shape, stream, custom);
        if (error != cudaSuccess)
            return error;
        if (p.shared_statics)
        {
            count_statics_kernel<<<1, 1, 0, stream>>>(p);
            if (const auto e = cudaGetLastError(); e != cudaSuccess) return e;
        }
        const u64 shared = p.relation_major ? align8(u64{p.context.num_relations} * 8) : 0;
        const auto custom_sizes = [&](const auto& block)
        {
            using Block = std::remove_cvref_t<decltype(block)>;
            p.relation_major ? custom_sizes_kernel<true, Block><<<1, k_block, shared, stream>>>(p, block)
                             : custom_sizes_kernel<false, Block><<<1, k_block, shared, stream>>>(p, block);
        };
        if (custom.links)
            custom_sizes(*custom.links);
        else if (custom)
            custom_sizes(*custom.plain);
        else if (shape.live)
            p.relation_major ? sizes_kernel<true, true><<<1, k_block, shared, stream>>>(p)
                             : sizes_kernel<false, true><<<1, k_block, shared, stream>>>(p);
        else
            p.relation_major ? sizes_kernel<true, false><<<1, k_block, shared, stream>>>(p)
                             : sizes_kernel<false, false><<<1, k_block, shared, stream>>>(p);
        return cudaGetLastError();
    });
}

cudaError_t launch_fill(const EncodeParams& p, const LaunchShape& shape, cudaStream_t stream, const Definition& custom)
{
    return kernel_launch([&]() -> cudaError_t
    {
        const cudaError_t error = with_launch_kernels(p, custom, [&](auto kernels)
                                                      { return kernels.fills(p, shape, stream, custom); });
        if (error != cudaSuccess)
            return error;
        if (p.zero_unused && (p.out.history_offsets || p.out.history_entity || p.out.history_dt) &&
            (!shape.live || runs_structured(p, shape.live, custom)))
        {
            const u64 entries = std::max(p.capacities.history, p.capacities.graphs + 1);
            const u32 blocks = std::min<u32>(blocks_for(entries), 4096);
            p.index64 ? zero_history_kernel<i64><<<blocks, k_block, 0, stream>>>(p)
                      : zero_history_kernel<i32><<<blocks, k_block, 0, stream>>>(p);
            if (const auto e = cudaGetLastError(); e != cudaSuccess) return e;
        }
        if (!p.shared_statics) return cudaSuccess;
        if (p.index64) fill_statics_kernel<i64><<<1, 1, 0, stream>>>(p);
        else fill_statics_kernel<i32><<<1, 1, 0, stream>>>(p);
        return cudaGetLastError();
    });
}

}  // namespace mymyr::cuda::detail
