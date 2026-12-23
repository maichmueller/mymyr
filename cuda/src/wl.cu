// The kernels of the Weisfeiler-Leman refinement (include/mymyr/cuda/wl.hpp). They run the workers of
// encoding/wl_launch.hpp, which hold everything that a colour depends on. Compiled by nvcc as C++23.

#include "lane_group.cuh"
#include "live_scan.cuh"
#include "wl_kernels.hpp"

#include <algorithm>

namespace mymyr::cuda::detail
{
namespace wl = mymyr::encoding::wl;

namespace
{
constexpr u32 k_block = 256;
constexpr u32 k_warp = 32;
static_assert(wl::Tuning{}.lanes == k_warp && wl::Tuning{}.line_lanes == k_warp);

/// The memory operations of lanes that share a graph, and those of the workers of a launch.
struct AtomicMemory
{
    using Word = unsigned long long;

    __device__ static Word* word(u64& at) { return reinterpret_cast<Word*>(&at); }
    __device__ void add(u64& at, u64 x) const { atomicAdd(word(at), static_cast<Word>(x)); }
    __device__ void mark(u64& at, u64 bits) const { atomicOr(word(at), static_cast<Word>(bits)); }
    __device__ u64 load(u64& at) const { return *static_cast<volatile u64*>(&at); }
    __device__ u64 exchange(u64& at, u64 expected, u64 value) const
    {
        return atomicCAS(word(at), static_cast<Word>(expected), static_cast<Word>(value));
    }
    __device__ u32 take(u32& at, u32 n) const { return atomicAdd(&at, n); }
    __device__ u64 take(u64& at, u64 n) const { return atomicAdd(word(at), static_cast<Word>(n)); }
    __device__ void least(u64& at, u64 x) const { atomicMin(word(at), static_cast<Word>(x)); }
};

template<class I>
__global__ void begin_kernel(const __grid_constant__ wl::Launch<I> p)
{
    wl::begin_launch(p, u64{blockIdx.x} * blockDim.x + threadIdx.x, u64{gridDim.x} * blockDim.x);
}

/// BatchView::other_tuples of the live graphs.
template<class I>
struct OtherTuples
{
    const I* relation_offsets;
    const u64* graphs;
    u32 relations, first_numeric;

    __device__ u64 live(u64) const { return *graphs; }
    __device__ u64 operator()(u64 g) const
    {
        return static_cast<u64>(relation_offsets[g * relations + first_numeric] - relation_offsets[g * relations]);
    }
};

/// A warp for each worker of the first launch of level 1.
template<class I, bool Stable>
__global__ void level_one_kernel(const __grid_constant__ wl::Launch<I> p)
{
    const u64 worker = (u64{blockIdx.x} * blockDim.x + threadIdx.x) / k_warp;
    if (worker < p.plan.workers)
        wl::level_one_worker<Stable>(p, false, worker, LaneGroup<k_warp>{}, AtomicMemory{});
}

/// A block for each worker of its second launch.
template<class I, bool Stable>
__global__ void wide_level_one_kernel(const __grid_constant__ wl::Launch<I> p)
{
    __shared__ BlockGroup::Words words;
    wl::level_one_worker<Stable>(p, true, blockIdx.x, BlockGroup(words), AtomicMemory{});
}

/// A block for each worker of the size class.
template<class I, u32 K, bool Stable>
__global__ void tuple_kernel(const __grid_constant__ wl::Launch<I> p, u32 index)
{
    __shared__ BlockGroup::Words words;
    extern __shared__ u64 local[];
    const wl::SizeClass& c = p.plan.size_class[index];
    const wl::launch::TupleParts part = wl::launch::tuple_parts(
        p.request, p.rule.set, c, p.extents.cells * sizeof(wl::Cell<I>), p.extents.static_arguments);
    u64* slots = c.local ? local : p.template at<u64>(p.plan.tuple_scratch + blockIdx.x * c.stride + part.lines);
    const u32 line = threadIdx.x / k_warp;
    const BlockGroup grp(words);
    const LaneGroup<k_warp> warp;
    const AtomicMemory memory;
    const wl::GroupFold<BlockGroup, LaneGroup<k_warp>, AtomicMemory> fold{
        grp, warp, memory, line, blockDim.x / k_warp, slots + 2 * c.bound * line};
    wl::tuple_worker<K, Stable>(p, index, blockIdx.x, grp, memory, fold);
}

template<class I, bool Stable>
cudaError_t launch_level_one(const wl::Launch<I>& p, cudaStream_t stream)
{
    const u32 blocks = static_cast<u32>((p.plan.workers * k_warp + k_block - 1) / k_block);
    level_one_kernel<I, Stable><<<blocks, k_block, 0, stream>>>(p);
    const cudaError_t error = cudaPeekAtLastError();
    if (error != cudaSuccess || p.plan.wide_workers == 0)
        return error;
    wide_level_one_kernel<I, Stable><<<static_cast<u32>(p.plan.wide_workers), p.plan.wide_lanes, 0, stream>>>(p);
    return cudaPeekAtLastError();
}

template<class I, bool Stable>
cudaError_t launch_tuples(const wl::Launch<I>& p, u32 index, cudaStream_t stream)
{
    const wl::SizeClass& c = p.plan.size_class[index];
    const u32 blocks = static_cast<u32>(c.workers);
    const size_t shared = c.local ? 2 * c.bound * sizeof(u64) * (c.lanes / k_warp) : 0;
    if (c.level == 2)
        tuple_kernel<I, 2, Stable><<<blocks, c.lanes, shared, stream>>>(p, index);
    else
        tuple_kernel<I, 3, Stable><<<blocks, c.lanes, shared, stream>>>(p, index);
    return cudaPeekAtLastError();
}
}  // namespace

u64 wl_scan_bytes(u64 graphs) { return live_scan::buffer_words(live_scan::tiles_for(graphs), 1) * sizeof(u64); }

template<class I>
cudaError_t launch_wl(const wl::Launch<I>& p, bool skip, cudaStream_t stream)
{
    const u64 words = wl::begin_words(p.request, p.extents);
    begin_kernel<I><<<static_cast<u32>(std::clamp<u64>(words / (k_block * 16), 1, 512)), k_block, 0, stream>>>(p);
    cudaError_t error = cudaPeekAtLastError();
    if (error != cudaSuccess || p.extents.graphs == 0)
        return error;
    if (skip)
    {
        const live_scan::State state =
            live_scan::state_at(p.template at<u64>(p.plan.scan), live_scan::tiles_for(p.extents.graphs), 1, 0);
        error = cudaMemsetAsync(state.flag, 0, state.tiles * sizeof(u32), stream);
        if (error == cudaSuccess)
            error = live_scan::launch(OtherTuples<I>{p.batch.relation_offsets, &p.head().graphs, p.batch.relations,
                                                     p.rule.first_numeric},
                                      p.extents.graphs, p.template at<u64>(p.plan.skip), state, stream);
        if (error != cudaSuccess)
            return error;
    }
    error = p.request.stable ? launch_level_one<I, true>(p, stream) : launch_level_one<I, false>(p, stream);
    for (u32 c = 0; c < p.plan.classes && error == cudaSuccess; ++c)
        error = p.request.stable ? launch_tuples<I, true>(p, c, stream) : launch_tuples<I, false>(p, c, stream);
    return error;
}
template cudaError_t launch_wl(const wl::Launch<i32>&, bool, cudaStream_t);
template cudaError_t launch_wl(const wl::Launch<i64>&, bool, cudaStream_t);
}  // namespace mymyr::cuda::detail
