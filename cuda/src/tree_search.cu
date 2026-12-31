// The device kernels of the tree searches of a batch (include/mymyr/cuda/tree_search_kernels.hpp): the parts of
// HostBatchSearch that are a tree search's, with the steps of rl/tree_search.hpp on a warp per search, whose lanes share
// the edges of a node. Compiled by nvcc as C++23 without fused multiply-add.

#include "mymyr/cuda/tree_search_kernels.hpp"
#include "mymyr/rl/tree_search.hpp"

#include <cub/device/device_scan.cuh>

namespace mymyr::cuda::searchk
{
namespace bs = rl::batch_search;
namespace ts = rl::tree_search;

namespace
{
constexpr u32 k_block = 256;

unsigned grid_for(u64 n)
{
    const u64 g = (n + k_block - 1) / k_block;
    return static_cast<unsigned>(g == 0 ? 1 : (g < 32768 ? g : 32768));
}

/// The elements of [0, n) of this thread.
#define MYMYR_FOR_ITEMS(i, n) \
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < static_cast<u64>(n); i += u64{gridDim.x} * blockDim.x)

__device__ __forceinline__ bool halted(const Args& x) { return x.a.batch_control[bs::k_halted] != 0; }

constexpr u32 k_warps = k_block / 32;

/// The 32 threads of a warp as the lanes of rl::tree_search (ts::OneLane).
struct Warp
{
    [[nodiscard]] __host__ __device__ static u32 lane()
    {
#ifdef __CUDA_ARCH__
        return threadIdx.x % 32;
#else
        return 0;
#endif
    }
    [[nodiscard]] __host__ __device__ static constexpr u32 width() { return 32; }
    template<class T>
    [[nodiscard]] __host__ __device__ static T reduce(T x)
    {
#ifdef __CUDA_ARCH__
        static_assert(sizeof(T) % sizeof(u32) == 0);
        for (u32 other = 16; other != 0; other /= 2)
        {
            u32 words[sizeof(T) / sizeof(u32)];
            __builtin_memcpy(words, &x, sizeof(T));
            for (u32& w : words)
                w = __shfl_xor_sync(0xFFFFFFFFu, w, other);
            T y = x;
            __builtin_memcpy(&y, words, sizeof(T));
            x = x.join(y);
        }
#endif
        return x;
    }
    __host__ __device__ static void sync()
    {
#ifdef __CUDA_ARCH__
        __syncwarp();
#endif
    }
};

/// The searches of this warp.
#define MYMYR_FOR_SEARCHES(b, n)                                                                   \
    for (u64 b = u64{blockIdx.x} * (blockDim.x / 32) + threadIdx.x / 32; b < static_cast<u64>(n); \
         b += u64{gridDim.x} * (blockDim.x / 32))

unsigned warp_grid_for(u64 searches)
{
    const u64 g = (searches + k_warps - 1) / k_warps;
    return static_cast<unsigned>(g == 0 ? 1 : (g < 32768 ? g : 32768));
}

/// HostBatchSearch::Impl::init_tree, one block per search.
__global__ void k_tree_init(Args x, Starts from, u32 max_edges)
{
    const u32 b = blockIdx.x, t = threadIdx.x;
    u32* c = x.a.control + u64{b} * bs::k_control_words;
    const u64 N = x.c.N, R = x.c.R, L = x.c.L, W = x.c.W;
    const u64 first = u64{b} * N, edge = u64{b} * max_edges;
    const u32 used = c[bs::k_nodes], edges = c[ts::control::k_edges];
    __syncthreads();
    for (u64 i = t; i < used; i += k_block)
    {
        const u64 n = first + i;
        for (u32 w = 0; w < R; ++w)
            x.a.states[n * R + w] = 0;
        x.a.parent[n] = 0;
        x.a.index[n] = 0;
        x.a.schema[n] = 0;
        for (u32 l = 0; l < L; ++l)
            x.a.binding[n * L + l] = 0;
        x.a.depth[n] = 0;
        x.a.flags[n] = 0;
        x.a.node_hash[n] = 0;
        x.a.node_edge[n] = 0;
        x.a.reward[n] = 0;
        x.a.visits[n] = 0;
        x.a.returns[n] = 0;
        x.a.raw_value[n] = 0;
        x.a.first_edge[n] = 0;
        x.a.num_edges[n] = 0;
    }
    for (u64 i = t; i < edges; i += k_block)
    {
        const u64 e = edge + i;
        for (u32 w = 0; w < R; ++w)
            x.a.edge_states[e * R + w] = 0;
        x.a.edge_schema[e] = 0;
        for (u32 l = 0; l < L; ++l)
            x.a.edge_binding[e * L + l] = 0;
        x.a.edge_logit[e] = 0;
        x.a.edge_reward[e] = 0;
        x.a.edge_child[e] = 0;
        x.a.edge_flags[e] = 0;
        x.a.edge_gumbel[e] = 0;
    }
    for (u64 w = t; w < W; w += k_block)
    {
        x.a.goal_pos[u64{b} * W + w] = from.goal_pos[u64{b} * W + w];
        x.a.goal_neg[u64{b} * W + w] = from.goal_neg[u64{b} * W + w];
    }
    __syncthreads();
    if (t != 0)
        return;
    for (u32 w = 0; w < bs::k_control_words; ++w)
        c[w] = 0;
    x.a.task_ids[b] = from.task_ids[b];
    x.a.has_goals[b] = from.has_goals;
    x.a.seeds[b] = x.a.env_ids[b] = x.a.draws[b] = 0;
    x.a.noise[b] = 0;
    for (u32 w = 0; w < R; ++w)
        x.a.states[first * R + w] = from.rows[u64{b} * R + w];
    x.a.node_hash[first] = from.hash[b];
    x.a.parent[first] = x.a.index[first] = x.a.schema[first] = x.a.node_edge[first] = -1;
    for (u32 l = 0; l < L; ++l)
        x.a.binding[first * L + l] = -1;
    x.a.flags[first] = static_cast<u8>(from.flags[b]);
    c[bs::k_nodes] = 1;
    c[bs::k_goal_node] = static_cast<u32>(from.goal_node[b]);
    c[ts::control::k_flat] = ts::k_flat_exponent;
    c[bs::k_status] = from.status[b];
    c[ts::control::k_leaf_edge] =
        static_cast<u32>(from.status[b] == bs::k_running_status ? ts::k_root_leaf : ts::k_no_leaf);
}

__global__ void k_tree_select(Args x, ts::Params p)
{
    if (halted(x))
        return;
    MYMYR_FOR_SEARCHES(b, x.a.searches)
    {
        const ts::Tree t{p, x.a, static_cast<u32>(b)};
        const bool walks = t.running() && t.leaf() == ts::k_no_leaf;
        __syncwarp();  // lane 0 writes these words at the end of the walk
        if (walks)
            t.select(Warp{});
    }
}

__global__ void k_tree_want(Args x, ts::Params p)
{
    MYMYR_FOR_ITEMS(b, u64{x.a.searches} + 1)
    {
        u32 want = 0;
        if (b < x.a.searches && !halted(x))
        {
            const ts::Tree t{p, x.a, static_cast<u32>(b)};
            want = t.running() && t.leaf() != ts::k_no_leaf;
        }
        x.d.want[b] = want;
    }
}

__global__ void k_tree_parents(Args x, ts::Params p)
{
    if (halted(x))
        return;
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        const ts::Tree t{p, x.a, static_cast<u32>(b)};
        const u32 at = x.d.begins[b], take = x.d.want[b];
        t.word(bs::k_batch_begin) = at;
        t.word(bs::k_batch_take) = take;
        if (b + 1 == x.a.searches)
            x.d.words[k_used] = x.d.begins[b + 1];
        if (!take)
            continue;
        const i32 leaf = t.leaf();
        const u64* row = leaf == ts::k_root_leaf ? t.node_row(0) : t.edge_row(static_cast<u32>(leaf));
        for (u32 w = 0; w < x.c.R; ++w)
            x.a.parent_states[u64{at} * x.c.R + w] = row[w];
        const i32 task = x.a.task_ids[b];
        x.a.parent_ids[at] = task;
        x.a.parent_search[at] = static_cast<i32>(b);
        x.d.ids[at] = x.t.local_ids[task];
    }
}

/// launch_numeric_failures: a search whose parent the expansion could not take fails, and the step takes none.
__global__ void k_tree_numeric_failures(Args x, ts::Params p)
{
    if (halted(x) || !(*x.d.status & 4u))
        return;
    if (blockIdx.x == 0 && threadIdx.x == 0)
        x.d.words[k_used] = 0;
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        const ts::Tree t{p, x.a, static_cast<u32>(b)};
        if (t.word(bs::k_batch_take))
        {
            t.word(bs::k_batch_take) = 0;
            t.fail(bs::Failure::NotInt32);
        }
    }
}

/// A word of the expansion's offsets, which saturate at 2^32 - 1 and do not decrease as unsigned words.
__device__ __forceinline__ u32 offset_of(const i32* offsets, u64 i) { return static_cast<u32>(offsets[i]); }

/// The leading parents whose rows fit a step, and the words that launch_action_batch reads.
__global__ void k_tree_fit(Args x)
{
    if (halted(x))
        return;
    const u32 used = x.d.words[k_used];
    u32 lo = 0, hi = used;
    while (lo < hi)
    {
        const u32 mid = lo + (hi - lo) / 2;
        if (offset_of(x.a.offsets, mid + 1) <= x.c.M)
            lo = mid + 1;
        else
            hi = mid;
    }
    const u32 written = used ? offset_of(x.a.offsets, used) : 0;
    x.d.words[k_fit] = lo;
    x.d.words[k_written] = written < x.c.M ? written : x.c.M;
    x.d.words[k_total] = offset_of(x.a.offsets, lo);
}

__global__ void k_tree_accept(Args x, ts::Params p)
{
    if (halted(x))
        return;
    const u32 fit = x.d.words[k_fit];
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        const ts::Tree t{p, x.a, static_cast<u32>(b)};
        const u32 at = t.word(bs::k_batch_begin);
        if (!t.word(bs::k_batch_take) || at < fit)
            continue;
        t.word(bs::k_batch_take) = 0;
        // alone, a state whose successors do not fit never will; else it waits for the next step
        const u32 first = offset_of(x.a.offsets, 1);
        if (at != 0 || first <= x.c.M)
            continue;
        if (t.leaf() == ts::k_root_leaf && (x.a.flags[t.node_at(0)] & ts::k_root_goal))
            t.end_goal_start(first);
        else
            t.fail(bs::Failure::Successors);
    }
}

/// The goal flags past the rows of the step are 0 (an expansion may write those of its zero rows there).
__global__ void k_tree_goal_tail(Args x)
{
    if (halted(x))
        return;
    const u32 total = x.d.words[k_total];
    MYMYR_FOR_ITEMS(i, x.c.M)
    {
        if (i >= total)
            x.a.succ_goal[i] = 0;
    }
}

/// The rows of an expansion as rl::tree_search::Tree::insert takes them.
struct Rows
{
    const Args& x;
    u32 b;

    [[nodiscard]] MYMYR_HD const u64* row(u32 r) const { return x.a.succ + u64{r} * x.c.R; }
    [[nodiscard]] MYMYR_HD i32 schema(u32 r) const { return x.a.succ_schema[r]; }
    [[nodiscard]] MYMYR_HD const i32* binding(u32 r) const { return x.a.succ_binding + u64{r} * x.c.L; }
    [[nodiscard]] MYMYR_HD bool goal(u32 r) const
    {
        if (!x.a.has_goals[b])
            return x.a.succ_goal[r] != 0;
        const u64* state = row(r);
        const u64* pos = x.a.goal_pos + u64{b} * x.c.W;
        const u64* neg = x.a.goal_neg + u64{b} * x.c.W;
        for (u32 w = 0; w < x.c.W; ++w)
            if ((state[w] & pos[w]) != pos[w] || (state[w] & neg[w]))
                return false;
        return true;
    }
    [[nodiscard]] MYMYR_HD f64 cost(u32 r) const
    {
        const i32 task = x.a.task_ids[b];
        return costs::evaluate(x.t.program, static_cast<u32>(x.t.local_ids[task]), static_cast<u32>(schema(r)),
                               reinterpret_cast<const u32*>(binding(r)));
    }
};

__global__ void k_tree_insert(Args x, ts::Params p, const f32* logits, const f32* values, u32 flat_exponent)
{
    if (halted(x))
        return;
    MYMYR_FOR_SEARCHES(b, x.a.searches)
    {
        const ts::Tree t{p, x.a, static_cast<u32>(b)};
        const u32 take = t.word(bs::k_batch_take), at = t.word(bs::k_batch_begin);
        const bool taken = take && t.running();
        __syncwarp();
        if (Warp::lane() == 0)
        {
            t.word(bs::k_batch_take) = 0;
            if (taken)
            {
                u32& flat = t.word(ts::control::k_flat);
                flat = flat < flat_exponent ? flat : flat_exponent;
            }
        }
        __syncwarp();
        if (!taken)
            continue;
        const u32 first = offset_of(x.a.offsets, at);
        const u32 count = offset_of(x.a.offsets, u64{at} + 1) - first;
        t.insert(first, count, logits, values[at], Rows{x, static_cast<u32>(b)}, Warp{});
    }
}

__global__ void k_tree_result(Args x, ts::Params p, TreeOutputs out)
{
    const u32 L = x.c.L;
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        const ts::Tree t{p, x.a, static_cast<u32>(b)};
        const u64 at = static_cast<u64>(out.begin[b]);
        const u64 room = at < out.rows ? out.rows - at : 0;
        const u64 to = room ? at : 0;
        t.result(out.action[b], out.value[b], out.raw_value[b], out.policy + to, out.visits + to, out.q + to,
                 static_cast<u32>(room < 0xFFFFFFFFu ? room : 0xFFFFFFFFu));
        out.schema[b] = -1;
        for (u32 l = 0; l < L; ++l)
            out.binding[b * L + l] = -1;
        if (out.action[b] < 0)
            continue;
        const u64 e = t.edge_at(static_cast<u32>(x.a.first_edge[t.node_at(0)] + out.action[b]));
        out.schema[b] = x.a.edge_schema[e];
        for (u32 l = 0; l < L; ++l)
            out.binding[b * L + l] = x.a.edge_binding[e * L + l];
    }
}

#undef MYMYR_FOR_SEARCHES
#undef MYMYR_FOR_ITEMS
}  // namespace

#define MYMYR_LAUNCH(...)                                               \
    do                                                                  \
    {                                                                   \
        __VA_ARGS__;                                                    \
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) \
            return e;                                                   \
    } while (false)

cudaError_t launch_tree_init(const Args& x, const Starts& from, u32 max_edges, cudaStream_t s)
{
    if (x.a.searches)
        MYMYR_LAUNCH(k_tree_init<<<x.a.searches, k_block, 0, s>>>(x, from, max_edges));
    return cudaSuccess;
}

cudaError_t launch_tree_select(const Args& x, const rl::tree_search::Params& p, cudaStream_t s)
{
    MYMYR_LAUNCH(k_tree_select<<<warp_grid_for(x.a.searches), k_block, 0, s>>>(x, p));
    return cudaSuccess;
}

cudaError_t launch_tree_gather(const Args& x, const rl::tree_search::Params& p, cudaStream_t s)
{
    const u64 n = u64{x.a.searches} + 1;
    MYMYR_LAUNCH(k_tree_want<<<grid_for(n), k_block, 0, s>>>(x, p));
    size_t bytes = x.d.scan_bytes;
    if (const cudaError_t e = cub::DeviceScan::ExclusiveSum(x.d.scan, bytes, x.d.want, x.d.begins, n, s);
        e != cudaSuccess)
        return e;
    MYMYR_LAUNCH(k_tree_parents<<<grid_for(x.a.searches), k_block, 0, s>>>(x, p));
    return cudaSuccess;
}

cudaError_t launch_tree_numeric_failures(const Args& x, const rl::tree_search::Params& p, cudaStream_t s)
{
    MYMYR_LAUNCH(k_tree_numeric_failures<<<grid_for(x.a.searches), k_block, 0, s>>>(x, p));
    return cudaSuccess;
}

cudaError_t launch_tree_accept(const Args& x, const rl::tree_search::Params& p, cudaStream_t s)
{
    MYMYR_LAUNCH(k_tree_fit<<<1, 1, 0, s>>>(x));
    MYMYR_LAUNCH(k_tree_accept<<<grid_for(x.a.searches), k_block, 0, s>>>(x, p));
    MYMYR_LAUNCH(k_tree_goal_tail<<<grid_for(x.c.M), k_block, 0, s>>>(x));
    return cudaSuccess;
}

cudaError_t launch_tree_insert(const Args& x, const rl::tree_search::Params& p, const f32* logits, const f32* values,
                               u32 flat_exponent, cudaStream_t s)
{
    MYMYR_LAUNCH(k_tree_insert<<<warp_grid_for(x.a.searches), k_block, 0, s>>>(x, p, logits, values, flat_exponent));
    return cudaSuccess;
}

cudaError_t launch_tree_result(const Args& x, const rl::tree_search::Params& p, const TreeOutputs& out,
                               cudaStream_t s)
{
    MYMYR_LAUNCH(k_tree_result<<<grid_for(x.a.searches), k_block, 0, s>>>(x, p, out));
    return cudaSuccess;
}
}  // namespace mymyr::cuda::searchk
