// The device kernels of the searches of a batch (include/mymyr/cuda/batch_search_kernels.hpp): what
// src/mymyr/rl/batch_search.cpp does sequentially, in kernels whose results do not depend on how the threads are
// scheduled. The rows of a step are inserted into the searches' tables at once (the smallest row wins among equal
// states), numbered by a prefix sum, and the relaxations of a node are reduced to the one row that the sequential rules
// would link. Compiled by nvcc as C++23 without fused multiply-add.

#include "mymyr/cuda/batch_search_kernels.hpp"
#include "mymyr/rl/row_status.hpp"

#include <cub/block/block_merge_sort.cuh>
#include <cub/block/block_reduce.cuh>
#include <cub/block/block_scan.cuh>
#include <cub/device/device_scan.cuh>

namespace mymyr::cuda::searchk
{
namespace bs = rl::batch_search;
using search::SearchStatus;

namespace
{
constexpr u32 k_block = 256;
constexpr u32 k_none = 0xFFFFFFFFu;
constexpr u32 k_pending_ref = 0x80000000u;  // a table slot of a row of this step: k_pending_ref | row
constexpr u64 k_tag = 0xFFFFFFFF00000000ull;
constexpr u64 k_max_u64 = ~u64{0};

unsigned grid_for(u64 n)
{
    const u64 g = (n + k_block - 1) / k_block;
    return static_cast<unsigned>(g == 0 ? 1 : (g < 32768 ? g : 32768));
}

/// The elements of [0, n) of this thread.
#define MYMYR_FOR_ITEMS(i, n) \
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < static_cast<u64>(n); i += u64{gridDim.x} * blockDim.x)

__device__ __forceinline__ u32* control(const Args& x, u32 b) { return x.a.control + u64{b} * bs::k_control_words; }
__device__ __forceinline__ bool halted(const Args& x) { return x.a.batch_control[bs::k_halted] != 0; }
__device__ __forceinline__ bool running(const u32* c) { return c[bs::k_status] == bs::k_running_status; }

__device__ __forceinline__ void finish(u32* c, SearchStatus status)
{
    // the host searches drop the transitions of a round that a budget stops, so its reopenings do not count
    if (status == SearchStatus::OutOfStates)
        c[bs::k_reopened] = c[bs::k_round_reopened];
    c[bs::k_status] = bs::status_code(status);
}
__device__ __forceinline__ void fail(u32* c, bs::Failure why)
{
    c[bs::k_reason] = static_cast<u32>(why);
    finish(c, SearchStatus::Failed);
}

/// The end of the states that a round of state scores values (HostBatchSearch::Impl::valued_end).
__device__ __forceinline__ u32 valued_end(const Args& x, const u32* c)
{
    const u32 goal = c[bs::k_goal_node];
    return x.c.algorithm == static_cast<u32>(bs::Algorithm::Gbfs) && static_cast<i32>(goal) >= 0 ? goal
                                                                                                 : c[bs::k_nodes];
}

__device__ __forceinline__ void copy_words(u64* to, const u64* from, u32 n)
{
    for (u32 w = 0; w < n; ++w)
        to[w] = from[w];
}

__device__ __forceinline__ bool lookahead(const Args& x) { return x.c.algorithm == static_cast<u32>(bs::Algorithm::Iw); }

/// Whether the rows of the parents that search b expands next go into its table, which then bounds them (IW: only
/// those of the start, which is alone in its step).
__device__ __forceinline__ bool into_table(const Args& x, u32 b, const u32* c)
{
    return !lookahead(x) ||
           (x.c.root_successors && x.a.frontier[u64{b} * x.c.K + c[bs::k_frontier_next]] == 0);
}

// ------------------------------------------------------------------------------------------------ init

__global__ void k_init(Args x, Starts from)
{
    const u32 b = blockIdx.x, t = threadIdx.x;
    u32* c = control(x, b);
    const u32 N = x.c.N, R = x.c.R, L = x.c.L, K = x.c.K, W = x.c.W;
    const u64 first = u64{b} * N;
    const u32 used = c[bs::k_nodes];
    __syncthreads();
    if (used)
    {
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
            if (!lookahead(x))
            {
                x.a.g[n] = 0;
                x.a.h[n] = 0;
                x.a.seq[n] = 0;
            }
            else if (x.c.root_successors)
                x.a.pruned[n] = 0;
            x.a.flags[n] = 0;
            if (x.c.path_costs)
                x.a.path_cost[n] = 0;
            if (x.c.cheaper)
                x.a.cheaper[n] = 0;
        }
        for (u64 i = t; x.a.table && i < x.c.H; i += k_block)
            x.a.table[u64{b} * x.c.H + i] = 0;
        if (x.c.stale)
            for (u64 i = t; i < N; i += k_block)
            {
                x.a.stale_g[first + i] = 0;
                x.a.stale_seq[first + i] = 0;
                x.a.stale_node[first + i] = 0;
            }
    }
    if (lookahead(x))  // the parents of the nodes that are not stored are -1
        for (u64 i = t; i < (used ? used : N); i += k_block)
            x.a.parent[first + i] = -1;
    for (u32 k = t; k < K; k += k_block)
    {
        x.a.frontier[u64{b} * K + k] = 0;
        if (!lookahead(x))
        {
            x.a.frontier_g[u64{b} * K + k] = 0;
            x.a.frontier_depth[u64{b} * K + k] = 0;
        }
    }
    for (u32 w = t; w < W; w += k_block)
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
    copy_words(x.a.states + first * R, from.rows + u64{b} * R, R);
    x.a.parent[first] = x.a.index[first] = x.a.schema[first] = -1;
    for (u32 l = 0; l < L; ++l)
        x.a.binding[first * L + l] = -1;
    x.a.depth[first] = 0;
    if (!lookahead(x))
    {
        x.a.g[first] = from.g[b];
        x.a.h[first] = 0;
        x.a.seq[first] = 0;
    }
    else
        copy_words(x.a.seen + u64{b} * W, from.rows + u64{b} * R, W);
    if (x.c.path_costs)
        x.a.path_cost[first] = from.path_cost[b];
    if (x.a.table)
        x.a.table[u64{b} * x.c.H + (from.hash[b] & (x.c.H - 1))] = bs::table_slot(from.hash[b], 0);
    x.a.flags[first] = static_cast<u8>(from.flags[b]);
    c[bs::k_nodes] = 1;
    c[bs::k_goal_node] = static_cast<u32>(from.goal_node[b]);
    c[bs::k_status] = from.status[b];
    c[bs::k_pending] = from.pending[b];
    c[bs::k_reason] = from.reason[b];
}

__global__ void k_init_set(Args x)
{
    for (u32 w = 0; w < bs::k_batch_words; ++w)
        x.a.batch_control[w] = 0;
    x.a.count[0] = 0;
    for (u32 w = 0; w < k_words; ++w)
        x.d.words[w] = 0;
}

// ------------------------------------------------------------------------------------------------ selection

__global__ void k_begin(Args x)
{
    x.a.count[0] = 0;
    x.a.batch_control[bs::k_rows] = 0;
    x.d.words[k_used] = 0;
    x.d.words[k_written] = 0;
    x.d.words[k_total] = 0;
    x.d.words[k_fit] = 0;
}

/// A key without initializers, for shared memory.
struct Key128
{
    u64 hi, lo;
};
__device__ __forceinline__ bool less(const Key128& a, const Key128& b)
{
    return a.hi != b.hi ? a.hi < b.hi : a.lo < b.lo;
}
__device__ __forceinline__ Key128 key_of(const bs::Key& k) { return {k.hi, k.lo}; }
struct KeyLess
{
    __device__ __forceinline__ bool operator()(const Key128& a, const Key128& b) const { return less(a, b); }
};

struct Goal
{
    Key128 key;
    u32 node;
};
struct FirstGoal
{
    __device__ __forceinline__ Goal operator()(const Goal& a, const Goal& b) const
    {
        return less(b.key, a.key) ? b : a;
    }
};

struct Stage
{
    Key128 key[k_block];
    u32 node[k_block];
};

__host__ __device__ constexpr u64 max_of(u64 a, u64 b) { return a > b ? a : b; }

/// The next frontier of the searches whose round is complete, or their end: one block per search, which keeps the best
/// K states (K <= I * 256 - 256) in the registers of its threads, sorted, and merges the nodes into them 256 at a time.
template<u32 I>
__global__ void k_select(Args x)
{
    using Sort = cub::BlockMergeSort<Key128, k_block, I, u32>;
    using Scan = cub::BlockScan<u32, k_block>;
    using Sum = cub::BlockReduce<u32, k_block>;
    using Best = cub::BlockReduce<Goal, k_block>;
    constexpr u64 k_temp = max_of(sizeof(Stage), max_of(sizeof(typename Sort::TempStorage),
                                                        max_of(sizeof(typename Scan::TempStorage),
                                                               max_of(sizeof(typename Sum::TempStorage),
                                                                      sizeof(typename Best::TempStorage)))));
    static_assert(k_temp <= 40 * 1024, "the selection's shared memory");
    __shared__ __align__(16) unsigned char temp[k_temp];
    __shared__ u64 shared_hi, shared_lo;
    __shared__ u32 shared_node;
    Stage& stage = *reinterpret_cast<Stage*>(temp);
    auto& sort_temp = *reinterpret_cast<typename Sort::TempStorage*>(temp);
    auto& scan_temp = *reinterpret_cast<typename Scan::TempStorage*>(temp);
    auto& sum_temp = *reinterpret_cast<typename Sum::TempStorage*>(temp);
    auto& best_temp = *reinterpret_cast<typename Best::TempStorage*>(temp);

    const u32 b = blockIdx.x, t = threadIdx.x;
    u32* c = control(x, b);
    if (x.c.stale && t == 0)
        x.d.want[b] = 0;  // entries marked for removal
    const bool commits = !halted(x) && running(c) && c[bs::k_frontier_next] == c[bs::k_frontier_count] &&
                         (c[bs::k_cut] || c[bs::k_pending] >= valued_end(x, c));
    const bool cut_before = c[bs::k_cut] != 0;
    const bool beam = x.c.algorithm == static_cast<u32>(bs::Algorithm::Beam);
    const bool astar = x.c.algorithm == static_cast<u32>(bs::Algorithm::Astar);
    const bool solved_before = !beam && !astar && static_cast<i32>(c[bs::k_goal_node]) >= 0;
    const u32 nodes = c[bs::k_nodes], expanded = c[bs::k_expanded];
    __syncthreads();
    if (!commits)
        return;
    if (cut_before || solved_before)
    {
        // max_expanded ended the round (its goal, if it has one, does not count), or GBFS reached its goal
        if (t == 0)
            finish(c, cut_before ? SearchStatus::OutOfStates : SearchStatus::Solved);
        return;
    }
    if (t == 0)
        c[bs::k_round_reopened] = c[bs::k_reopened];

    const u32 K = x.c.K, max_depth = x.c.max_depth;
    const u64 left = x.c.max_expanded > expanded ? x.c.max_expanded - expanded : 0;
    const u64 first = u64{b} * x.c.N;
    const f64 g0 = x.a.g[first];
    const Key128 none{k_max_u64, k_max_u64};
    Key128 keys[I];
    u32 vals[I];
#pragma unroll
    for (u32 j = 0; j < I; ++j)
    {
        keys[j] = none;
        vals[j] = k_none;
    }
    u32 n = 0;  // the states kept, sorted: item j of thread t is number t * I + j
    Key128 threshold = none;
    Goal goal{none, k_none};
    for (u32 base = 0; base < nodes; base += k_block)
    {
        const u32 i = base + t;
        Key128 key = none;
        bool eligible = false;
        if (i < nodes)
        {
            const u64 m = first + i;
            const u8 f = x.a.flags[m];
            if (beam)
            {
                if (f & bs::k_candidate)
                {
                    x.a.flags[m] = static_cast<u8>(f & ~bs::k_candidate);
                    key = key_of(bs::h_key(x.a.h[m], x.a.g[m], x.a.seq[m]));
                    eligible = true;
                }
            }
            else if ((f & bs::k_status_mask) == bs::k_open)
            {
                if (astar)
                {
                    const bool is_goal = f & bs::k_goal_flag;
                    const Key128 k = key_of(bs::f_key(x.a.g[m], g0, x.c.weight, x.a.h[m], is_goal, x.a.seq[m]));
                    if (!is_goal)
                    {
                        key = k;
                        eligible = true;
                    }
                    else if (less(k, goal.key))
                        goal = {k, i};
                }
                else if (static_cast<u32>(x.a.depth[m]) < max_depth)
                {
                    key = key_of(bs::h_key(x.a.h[m], x.a.g[m] - g0, x.a.seq[m]));
                    eligible = true;
                }
            }
        }
        const u32 below = eligible && (n < K || less(key, threshold));
        if (!__syncthreads_or(static_cast<int>(below)))
            continue;
        u32 pos = 0, more = 0;
        Scan(scan_temp).ExclusiveSum(below, pos, more);
        __syncthreads();
        if (below)
        {
            stage.key[pos] = key;
            stage.node[pos] = i;
        }
        __syncthreads();
#pragma unroll
        for (u32 j = 0; j < I; ++j)
        {
            const u32 at = t * I + j;
            if (at >= n && at < n + more)
            {
                keys[j] = stage.key[at - n];
                vals[j] = stage.node[at - n];
            }
        }
        __syncthreads();
        Sort(sort_temp).Sort(keys, vals, KeyLess{});
        __syncthreads();
        n = n + more < K ? n + more : K;
#pragma unroll
        for (u32 j = 0; j < I; ++j)
            if (t * I + j >= n)
            {
                keys[j] = none;
                vals[j] = k_none;
            }
        if (n == K)
        {
            if (t == (K - 1) / I)
            {
                shared_hi = keys[(K - 1) % I].hi;
                shared_lo = keys[(K - 1) % I].lo;
            }
            __syncthreads();
            threshold = {shared_hi, shared_lo};
        }
        __syncthreads();
    }

    auto close = [&](u32 node)
    {
        u8& f = x.a.flags[first + node];
        f = static_cast<u8>((f & ~bs::k_status_mask) | bs::k_closed);
    };
    auto take = [&](u32 at, u32 node)
    {
        const u64 to = u64{b} * K + at;
        x.a.frontier[to] = static_cast<i32>(node);
        x.a.frontier_g[to] = x.a.g[first + node];
        x.a.frontier_depth[to] = x.a.depth[first + node];
    };
    auto sum = [&](u32 v)
    {
        u32 total = Sum(sum_temp).Sum(v);
        if (t == 0)
            shared_node = total;
        __syncthreads();
        total = shared_node;
        __syncthreads();
        return total;
    };

    u32 taken = 0;
    bool cut = false, solved = false;
    u32 goal_node = k_none;
    if (beam)
    {
        // max_expanded is checked before every state of the layer, one at the depth limit too
        u32 shallow[I], mine = 0;
#pragma unroll
        for (u32 j = 0; j < I; ++j)
        {
            shallow[j] = t * I + j < n && static_cast<u32>(x.a.depth[first + vals[j]]) < max_depth;
            mine += shallow[j];
        }
        __syncthreads();
        u32 before = 0, all = 0;
        Scan(scan_temp).ExclusiveSum(mine, before, all);
        __syncthreads();
        u32 stopped = 0;
#pragma unroll
        for (u32 j = 0; j < I; ++j)
        {
            if (t * I + j >= n)
                break;
            if (before >= left)
                stopped = 1;
            else
            {
                close(vals[j]);
                if (shallow[j])
                    take(before, vals[j]);
            }
            before += shallow[j];
        }
        cut = __syncthreads_or(static_cast<int>(stopped)) != 0;
        taken = all < left ? all : static_cast<u32>(left);
    }
    else
    {
        if (astar)
        {
            const Goal best = Best(best_temp).Reduce(goal, FirstGoal{});
            if (t == 0)
            {
                shared_hi = best.key.hi;
                shared_lo = best.key.lo;
                shared_node = best.node;
            }
            __syncthreads();
            goal = {{shared_hi, shared_lo}, shared_node};
            __syncthreads();
        }
        const bool has_goal = goal.node != k_none;
        // the states before the first goal: a goal ends the round
        u32 mine = 0;
#pragma unroll
        for (u32 j = 0; j < I; ++j)
            mine += t * I + j < n && (!has_goal || less(keys[j], goal.key));
        const u32 before_goal = sum(mine);
        const u32 L = left < K ? static_cast<u32>(left) : K;
        taken = before_goal < L ? before_goal : L;
        Key128 last = none;
        if (L > 0 && before_goal >= L)
        {
            if (t == (L - 1) / I)
            {
                shared_hi = keys[(L - 1) % I].hi;
                shared_lo = keys[(L - 1) % I].lo;
            }
            __syncthreads();
            last = {shared_hi, shared_lo};
            __syncthreads();
        }
        // an entry that the walk passes: fewer than L states precede it
        auto consumed = [&](const Key128& k) { return L > 0 && (before_goal < L || less(k, last)); };
#pragma unroll
        for (u32 j = 0; j < I; ++j)
            if (t * I + j < taken)
            {
                close(vals[j]);
                take(t * I + j, vals[j]);
            }
        __syncthreads();
        u32 passed = 0, unconsumed = 0;
        if (!astar)
        {
            // the states of the depth limit are closed as the walk passes them
            if (max_depth != ~u32{0})
                for (u64 i = t; i < nodes; i += k_block)
                {
                    const u64 m = first + i;
                    if ((x.a.flags[m] & bs::k_status_mask) != bs::k_open ||
                        static_cast<u32>(x.a.depth[m]) < max_depth)
                        continue;
                    const Key128 k = key_of(bs::h_key(x.a.h[m], x.a.g[m] - g0, x.a.seq[m]));
                    if (consumed(k))
                        close(static_cast<u32>(i));
                    else
                        ++unconsumed;
                }
        }
        const u32 entries = x.c.stale && astar ? c[bs::k_stale] : 0;
        auto stale_key = [&](u64 i, u32 node)
        {
            return key_of(bs::f_key(x.a.stale_g[first + i], g0, x.c.weight, x.a.h[first + node], false,
                                    x.a.stale_seq[first + i]));
        };
        for (u64 i = t; i < entries; i += k_block)
        {
            const u32 node = static_cast<u32>(x.a.stale_node[first + i]);
            if ((x.a.flags[first + node] & bs::k_status_mask) == bs::k_dead_end)
                continue;
            const Key128 k = stale_key(i, node);
            if (has_goal && !less(k, goal.key))
                continue;
            ++passed;
            unconsumed += !consumed(k);
        }
        __syncthreads();
        const u32 all_unconsumed = sum(unconsumed);
        const u32 all_passed = sum(passed);
        solved = has_goal && before_goal == 0 && (left > 0 || all_passed == 0);
        goal_node = goal.node;
        cut = left < K && (before_goal > left || all_unconsumed > 0);
        if (!solved && entries)
        {
            // dead ends were never in the open list; passed entries leave it
            u32 marked = 0;
            for (u64 i = t; i < entries; i += k_block)
            {
                const u32 node = static_cast<u32>(x.a.stale_node[first + i]);
                bool gone = (x.a.flags[first + node] & bs::k_status_mask) == bs::k_dead_end;
                if (!gone)
                {
                    const Key128 k = stale_key(i, node);
                    gone = (!has_goal || less(k, goal.key)) && consumed(k);
                }
                if (gone)
                {
                    x.a.stale_node[first + i] = -1 - static_cast<i32>(node);
                    marked = 1;
                }
            }
            if (marked)
                x.d.want[b] = 1;
        }
    }
    __syncthreads();
    if (t != 0)
        return;
    if (solved)
    {
        c[bs::k_goal_node] = goal_node;
        finish(c, SearchStatus::Solved);
        return;
    }
    c[bs::k_frontier_count] = taken;
    c[bs::k_frontier_next] = 0;
    c[bs::k_cut] = cut;
    if (taken == 0)
        finish(c, cut ? SearchStatus::OutOfStates : SearchStatus::Exhausted);
}

/// The marked entries leave the arrays, from the back, each place taking the last entry.
__global__ void k_compact_stale(Args x)
{
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        if (!x.d.want[b])
            continue;
        u32* c = control(x, static_cast<u32>(b));
        const u64 first = b * x.c.N;
        f64* g = x.a.stale_g + first;
        u32* seq = x.a.stale_seq + first;
        i32* node = x.a.stale_node + first;
        u32 n = c[bs::k_stale];
        for (u32 i = n; i-- > 0;)
        {
            if (node[i] >= 0)
                continue;
            --n;
            if (i == n)
                node[i] = -1 - node[i];
            else
            {
                g[i] = g[n];
                seq[i] = seq[n];
                node[i] = node[n];
            }
        }
        c[bs::k_stale] = n;
    }
}

// ------------------------------------------------------------------------------------------------ gathering parents

__global__ void k_want_parents(Args x)
{
    MYMYR_FOR_ITEMS(b, u64{x.a.searches} + 1)
    {
        u32 want = 0;
        if (b < x.a.searches && !halted(x))
        {
            const u32* c = control(x, static_cast<u32>(b));
            want = running(c) ? c[bs::k_frontier_count] - c[bs::k_frontier_next] : 0;
        }
        x.d.want[b] = want;
    }
}

__global__ void k_assign_parents(Args x)
{
    if (halted(x))
        return;
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        u32* c = control(x, static_cast<u32>(b));
        const u32 P = x.c.P, begin = x.d.begins[b] < P ? x.d.begins[b] : P, want = x.d.want[b];
        c[bs::k_batch_begin] = begin;
        c[bs::k_batch_take] = want < P - begin ? want : P - begin;
        c[bs::k_fail_next] = 0;
        if (b + 1 == x.a.searches)
            x.d.words[k_used] = x.d.begins[b + 1] < P ? x.d.begins[b + 1] : P;
    }
}

__global__ void k_copy_parents(Args x)
{
    const u32 b = blockIdx.x;
    if (halted(x))
        return;
    const u32* c = control(x, b);
    const u32 begin = c[bs::k_batch_begin], take = c[bs::k_batch_take], R = x.c.R;
    const i32 task = x.a.task_ids[b];
    for (u32 i = threadIdx.x; i < take; i += k_block)
    {
        const u32 node = static_cast<u32>(x.a.frontier[u64{b} * x.c.K + c[bs::k_frontier_next] + i]);
        copy_words(x.a.parent_states + u64{begin + i} * R, x.a.states + (u64{b} * x.c.N + node) * R, R);
        x.a.parent_ids[begin + i] = task;
        x.a.parent_search[begin + i] = static_cast<i32>(b);
        x.d.ids[begin + i] = x.t.local_ids[task];
    }
}

__global__ void k_no_rows(Args x)
{
    if (!halted(x))
        x.a.offsets[0] = 0;
}

// ------------------------------------------------------------------------------------------------ accepting parents

/// The status of a numeric table's expansion with a successor value that is not an int32 (bit 2, i32 storage: the batch
/// wrote no successor): every search that had parents in this step fails, and the step takes none.
__global__ void k_numeric_failures(Args x)
{
    if (halted(x) || !(*x.d.status & 4u))
        return;
    if (blockIdx.x == 0 && threadIdx.x == 0)
        x.d.words[k_used] = 0;
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        u32* c = control(x, static_cast<u32>(b));
        if (c[bs::k_batch_take])
        {
            c[bs::k_batch_take] = 0;
            fail(c, bs::Failure::NotInt32);
        }
    }
}

/// A word of the expansion's offsets. Past 2^31 - 1 successors of a step the offsets leave the range of i32; as
/// unsigned words they still do not decrease, since the expansion saturates them at 2^32 - 1.
__device__ __forceinline__ u32 offset_of(const i32* offsets, u64 i) { return static_cast<u32>(offsets[i]); }

/// The number of i in [lo, hi) with offsets[i + 1] <= most: the offsets do not decrease.
__device__ __forceinline__ u32 fitting(const i32* offsets, u32 lo, u32 hi, i64 most)
{
    u32 from = lo, to = hi;
    while (from < to)
    {
        const u32 mid = from + (to - from) / 2;
        if (offset_of(offsets, mid + 1) <= most)
            from = mid + 1;
        else
            to = mid;
    }
    return from - lo;
}

__global__ void k_fit_parents(Args x)
{
    if (halted(x))
        return;
    const u32 used = x.d.words[k_used], fit = fitting(x.a.offsets, 0, used, x.c.M);
    const u32 written = used ? offset_of(x.a.offsets, used) : 0;
    x.d.words[k_fit] = fit;
    x.d.words[k_written] = written < x.c.M ? written : x.c.M;
    x.d.words[k_total] = offset_of(x.a.offsets, fit);
}

__global__ void k_accept(Args x)
{
    if (halted(x))
        return;
    const u32 fit = x.d.words[k_fit];
    const i64 room = static_cast<i64>(x.c.H - x.c.N);
    const i32* offsets = x.a.offsets;
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        u32* c = control(x, static_cast<u32>(b));
        const u32 begin = c[bs::k_batch_begin], take = c[bs::k_batch_take];
        const i64 first = take ? i64{offset_of(offsets, begin + 1)} - offset_of(offsets, begin) : 0;
        const i64 most = take && into_table(x, static_cast<u32>(b), c) ? room : i64{1} << 40;
        u32 accepted = 0;
        bs::Failure why = bs::Failure::None;
        if (take && begin == 0 && first > static_cast<i64>(x.c.M))
            why = bs::Failure::Successors;
        else if (take && begin < fit && first > most)  // taken alone: its first rows can still fill the store
        {
            why = bs::Failure::Table;
            accepted = 1;
        }
        else if (take)
        {
            const u32 end = begin + take < fit ? begin + take : fit;
            accepted = begin < end ? fitting(offsets, begin, end, offset_of(offsets, begin) + most) : 0;
        }
        c[bs::k_batch_take] = accepted;
        if (why != bs::Failure::None)
        {
            if (accepted)
                c[bs::k_fail_next] = static_cast<u32>(why);
            else
                fail(c, why);
        }
    }
}

__device__ __forceinline__ void pad_row(const Args& x, u64* states, i32* ids, i32* search, u64 i)
{
    copy_words(states + i * x.c.R, x.t.initial_rows + u64{x.a.pad_instance} * x.c.R, x.c.R);
    ids[i] = static_cast<i32>(x.a.pad_instance);
    search[i] = -1;
}

__global__ void k_batch_rows(Args x)
{
    if (halted(x))
        return;
    const u32 fit = x.d.words[k_fit], written = x.d.words[k_written], before = x.a.scratch_control[0];
    x.d.words[k_dirty] = written > before ? written : before;
    x.a.scratch_control[0] = x.d.words[k_total];
    x.a.count[0] = static_cast<i32>(fit);
    x.a.batch_control[bs::k_rows] = fit;
}

__global__ void k_action_rows(Args x)
{
    if (halted(x))
        return;
    const u32 fit = x.d.words[k_fit], dirty = x.d.words[k_dirty], R = x.c.R, L = x.c.L;
    const u32 total = x.d.words[k_total];
    MYMYR_FOR_ITEMS(i, x.c.M > x.c.P ? x.c.M : x.c.P)
    {
        if (i >= total && i < dirty)
        {
            for (u32 w = 0; w < R; ++w)
                x.a.succ[i * R + w] = 0;
            x.a.succ_schema[i] = 0;
            for (u32 l = 0; l < L; ++l)
                x.a.succ_binding[i * L + l] = 0;
            x.a.succ_parent[i] = 0;
            x.a.succ_goal[i] = 0;
        }
        if (i >= fit && i < x.c.P)
        {
            pad_row(x, x.a.parent_states, x.a.parent_ids, x.a.parent_search, i);
            x.a.offsets[i + 1] = static_cast<i32>(total);
        }
    }
}

// ------------------------------------------------------------------------------------------------ applying rows

__global__ void k_scratch_control(Args x)
{
    if (!halted(x) && x.d.words[k_written] > x.a.scratch_control[0])
        x.a.scratch_control[0] = x.d.words[k_written];
}

__global__ void k_apply_search(Args x)
{
    const bool stop = halted(x);
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        const u32* c = control(x, static_cast<u32>(b));
        SearchStep st{};
        st.begin = c[bs::k_batch_begin];
        st.take = c[bs::k_batch_take];
        st.active = !stop && running(c) && st.take > 0;
        st.bad = st.neg = st.full = st.goal_row = k_none;
        if (st.active)
        {
            st.first = static_cast<u32>(x.a.offsets[st.begin]);
            const u64 all = static_cast<u32>(x.a.offsets[st.begin + st.take]);
            const u64 most = into_table(x, static_cast<u32>(b), c) ? st.first + (x.c.H - x.c.N) : all;
            st.end = static_cast<u32>(all < most ? all : most);
            st.stop = st.first;
            st.nodes0 = c[bs::k_nodes];
            st.gen0 = c[bs::k_generated];
        }
        x.d.steps[b] = st;
    }
}

/// Row r of the step: its parent in the batch and its search; false for a row that the search does not apply (an
/// action of probability 0 included, whose g is infinite).
__device__ __forceinline__ bool row_of(const Args& x, u64 r, u32& p, u32& b)
{
    if (r >= x.d.words[k_total])
        return false;
    p = static_cast<u32>(x.a.succ_parent[r]);
    b = static_cast<u32>(x.a.parent_search[p]);
    const SearchStep& st = x.d.steps[b];
    return st.active && p - st.begin < st.take && r < st.end && st.nodes0 < x.c.N &&
           !(x.c.scores == static_cast<u32>(bs::Scores::Policy) && __builtin_isinf(x.d.g[r]));
}

/// The place in frontier arrays of parent p of search b.
__device__ __forceinline__ u64 frontier_at(const Args& x, u32 b, u32 p)
{
    return u64{b} * x.c.K + control(x, b)[bs::k_frontier_next] + (p - x.d.steps[b].begin);
}

/// The state of row r in the table of search b (d.slot): a stored node, or the first row of this step with that state.
__device__ __forceinline__ void insert_row(const Args& x, u32 b, u64 r)
{
    const u32 R = x.c.R;
    const u64* row = x.a.succ + r * R;
    const u64 h = bs::row_hash(row, R), tag = h & k_tag, mine = tag | k_pending_ref | r;
    unsigned long long* table = reinterpret_cast<unsigned long long*>(x.a.table + u64{b} * x.c.H);
    for (u64 j = h & (x.c.H - 1);; j = (j + 1) & (x.c.H - 1))
    {
        u64 s = __ldcg(table + j);
        if (s == 0)
        {
            s = atomicCAS(table + j, 0ull, static_cast<unsigned long long>(mine));
            if (s == 0)
            {
                x.d.slot[r] = static_cast<u32>(j);
                break;
            }
        }
        if ((s & k_tag) != tag)
            continue;
        const u32 ref = static_cast<u32>(s);
        const u64* other = ref & k_pending_ref ? x.a.succ + u64{ref & ~k_pending_ref} * R
                                               : x.a.states + (u64{b} * x.c.N + ref - 1) * R;
        u64 differ = 0;
        for (u32 w = 0; w < R; ++w)
            differ |= row[w] ^ other[w];
        if (differ)
            continue;
        // a slot of pending rows only ever changes to a smaller row of the same state
        if (ref & k_pending_ref)
            atomicMin(table + j, static_cast<unsigned long long>(mine));
        x.d.slot[r] = static_cast<u32>(j);
        break;
    }
}

/// Whether row r is the first row of this step with its state, which is not stored (after insert_row of every row).
__device__ __forceinline__ bool first_of_state(const Args& x, u32 b, u64 r)
{
    return static_cast<u32>(x.a.table[u64{b} * x.c.H + x.d.slot[r]]) == (k_pending_ref | static_cast<u32>(r));
}

/// The values of the rows of the accepted parents, g through each row, and its state in its search's table (insert_row).
__global__ void k_rows_in(Args x, const f32* values)
{
    if (halted(x))
        return;
    const bool policy = x.c.scores == static_cast<u32>(bs::Scores::Policy);
    const bool astar = x.c.algorithm == static_cast<u32>(bs::Algorithm::Astar);
    const u32 L = x.c.L, total = x.d.words[k_total];
    MYMYR_FOR_ITEMS(r, total)
    {
        const u32 p = static_cast<u32>(x.a.succ_parent[r]);
        const u32 b = static_cast<u32>(x.a.parent_search[p]);
        SearchStep& st = x.d.steps[b];
        if (!st.active || p - st.begin >= st.take)
            continue;
        if (values)
        {
            const f32 v = values[r], most = policy ? 1e-5f : __builtin_inff();
            const f32 least = policy ? -__builtin_inff() : 0.0f;
            if (!(v >= least && v <= most))  // all rows of the parent, before any of them is applied
                atomicMin(&st.bad, p);
        }
        if (r >= st.end || st.nodes0 >= x.c.N)
            continue;
        const i32 task = x.a.task_ids[b];
        const f64 cost = x.c.unit_costs
                             ? 1.0
                             : costs::evaluate(x.t.program, static_cast<u32>(x.t.local_ids[task]),
                                               static_cast<u32>(x.a.succ_schema[r]),
                                               reinterpret_cast<const u32*>(x.a.succ_binding + r * L));
        const f64 gp = x.a.frontier_g[frontier_at(x, b, p)];
        f64 g;
        if (policy)
        {
            const f64 d = -static_cast<f64>(values[r]);
            g = gp + (0.0 < d ? d : 0.0);
        }
        else
            g = gp + cost;
        x.d.g[r] = g;
        if (x.c.path_costs)
            x.d.cost[r] = cost;
        if (policy && __builtin_isinf(g))  // an action of probability 0 is never taken
            continue;
        if (astar && g < gp)
            atomicMin(&st.neg, static_cast<u32>(r));

        insert_row(x, b, r);
    }
}

__device__ __forceinline__ bool is_goal(const Args& x, u32 b, u64 r)
{
    if (!x.a.has_goals[b])
        return x.a.succ_goal[r] != 0;
    const u64* row = x.a.succ + r * x.c.R;
    const u64* pos = x.a.goal_pos + u64{b} * x.c.W;
    const u64* neg = x.a.goal_neg + u64{b} * x.c.W;
    for (u32 w = 0; w < x.c.W; ++w)
        if ((row[w] & pos[w]) != pos[w] || (row[w] & neg[w]))
            return false;
    return true;
}

/// Marks the rows that are the first of a state that is not stored.
__global__ void k_winners(Args x)
{
    const bool stop = halted(x);
    MYMYR_FOR_ITEMS(r, u64{x.c.M} + 1)
    {
        u32 p, b, winner = 0;
        if (!stop && row_of(x, r, p, b))
        {
            winner = first_of_state(x, b, r);
            if (winner)
                x.d.goal[r] = is_goal(x, b, r);
        }
        x.d.flags[r] = winner;
    }
}

/// The row that fills each store, and the rows that are tested for goals.
__global__ void k_events(Args x)
{
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        SearchStep& st = x.d.steps[b];
        if (!st.active)
            continue;
        if (st.nodes0 < x.c.N || lookahead(x))  // IW with max_nodes=1: the first successor that would be a node
        {
            const u32 need = st.nodes0 < x.c.N ? x.c.N - st.nodes0 : 1, before = x.d.rank[st.first];
            if (x.d.rank[st.end] - before >= need)
            {
                u32 from = st.first, to = st.end;  // the first r with rank[r + 1] - before >= need
                while (from < to)
                {
                    const u32 mid = from + (to - from) / 2;
                    if (x.d.rank[mid + 1] - before >= need)
                        to = mid;
                    else
                        from = mid + 1;
                }
                st.full = from;
            }
        }
        const u32 bad = st.bad == k_none ? k_none : static_cast<u32>(x.a.offsets[st.bad]);
        u32 limit = bad < st.neg ? bad : st.neg;
        st.limit = limit < st.full ? limit : st.full;
        if (lookahead(x) && st.full != k_none)  // IW: the node that fills the tree may be its goal node
            st.limit = st.full + 1;
    }
}

__global__ void k_goal_rows(Args x)
{
    if (halted(x))
        return;
    MYMYR_FOR_ITEMS(r, x.d.words[k_total])
    {
        if (!x.d.flags[r] || !x.d.goal[r])
            continue;
        const u32 b = static_cast<u32>(x.a.parent_search[x.a.succ_parent[r]]);
        SearchStep& st = x.d.steps[b];
        if (r < st.limit)
            atomicMin(&st.goal_row, static_cast<u32>(r));
    }
}

/// What ends each search first: the rows that it applies and the parents that it expands.
__global__ void k_outcomes(Args x)
{
    const bool beam = x.c.algorithm == static_cast<u32>(bs::Algorithm::Beam);
    const i64 room = static_cast<i64>(x.c.H - x.c.N);
    const i32* offsets = x.a.offsets;
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        SearchStep& st = x.d.steps[b];
        if (!st.active)
            continue;
        auto parent = [&](u32 r) { return static_cast<u32>(x.a.succ_parent[r]); };
        Outcome outcome = Outcome::None;
        u32 stop = st.end, np = st.take;
        if (st.nodes0 >= x.c.N)  // the start state alone fills the store
        {
            const bool bad = st.bad == st.begin;
            outcome = bad ? Outcome::BadValue : Outcome::Full;
            stop = st.first;
            np = bad ? 0 : 1;
        }
        else if (st.bad != k_none && static_cast<u32>(offsets[st.bad]) <= st.neg &&
                 static_cast<u32>(offsets[st.bad]) <= st.full)
        {
            outcome = Outcome::BadValue;
            stop = static_cast<u32>(offsets[st.bad]);
            np = st.bad - st.begin;
        }
        else if (st.neg != k_none && st.neg <= st.full)
        {
            outcome = Outcome::Negative;
            stop = st.neg;
            np = parent(st.neg) - st.begin + 1;
        }
        else if (st.full != k_none)
        {
            outcome = Outcome::Full;
            stop = st.full + 1;
            np = parent(st.full) - st.begin + 1;
        }
        if (beam && st.goal_row != k_none)
        {
            const u32 pg = parent(st.goal_row);
            if (i64{offsets[pg + 1]} - offsets[pg] <= room && !(outcome == Outcome::Full && parent(st.full) == pg))
            {
                outcome = Outcome::Solved;
                stop = static_cast<u32>(offsets[pg + 1]);
                np = pg - st.begin + 1;
            }
        }
        st.outcome = static_cast<u32>(outcome);
        st.stop = stop;
        st.np = np;
        st.added = x.d.rank[stop] - x.d.rank[st.first];
    }
}

/// Writes node n of search b as reached by row q of the step (parent, action, depth, g, seq).
__device__ __forceinline__ void link(const Args& x, u32 b, u64 n, u64 q)
{
    const u32 p = static_cast<u32>(x.a.succ_parent[q]), L = x.c.L;
    const SearchStep& st = x.d.steps[b];
    const u64 at = frontier_at(x, b, p);
    x.a.parent[n] = x.a.frontier[at];
    x.a.schema[n] = x.a.succ_schema[q];
    for (u32 l = 0; l < L; ++l)
        x.a.binding[n * L + l] = x.a.succ_binding[q * L + l];
    x.a.index[n] = static_cast<i32>(q - static_cast<u32>(x.a.offsets[p]));
    x.a.depth[n] = x.a.frontier_depth[at] + 1;
    x.a.g[n] = x.d.g[q];
    x.a.seq[n] = st.gen0 + static_cast<u32>(q - st.first) + 1;
}

/// The new states of the applied rows.
__global__ void k_new_nodes(Args x, const f32* values)
{
    if (halted(x))
        return;
    const bool beam = x.c.algorithm == static_cast<u32>(bs::Algorithm::Beam);
    const bool policy = x.c.scores == static_cast<u32>(bs::Scores::Policy);
    const bool action = x.c.scores == static_cast<u32>(bs::Scores::Action);
    const u32 R = x.c.R;
    MYMYR_FOR_ITEMS(r, x.d.words[k_total])
    {
        if (!x.d.flags[r])
            continue;
        const u32 b = static_cast<u32>(x.a.parent_search[x.a.succ_parent[r]]);
        const SearchStep& st = x.d.steps[b];
        if (r >= st.stop)
            continue;
        const u32 node = st.nodes0 + (x.d.rank[r] - x.d.rank[st.first]);
        const u64 n = u64{b} * x.c.N + node;
        x.d.node[r] = node;
        const u64* row = x.a.succ + r * R;
        copy_words(x.a.states + n * R, row, R);
        link(x, b, n, r);
        x.a.table[u64{b} * x.c.H + x.d.slot[r]] = bs::table_slot(bs::row_hash(row, R), node);
        if (x.c.path_costs)
            x.a.path_cost[n] = __builtin_inf();  // the rows to it set it (k_path_costs)
        if (r == st.full)  // the state that fills the store ends the search before any goal test
            continue;
        const u8 in_order = beam ? u8{bs::k_new | bs::k_candidate} : bs::k_open;
        u8 flags = x.d.goal[r] ? bs::k_goal_flag : u8{0};
        f32 hv = 0;
        if (policy)
            flags |= bs::k_evaluated | in_order;
        else if (action)
        {
            hv = values[r];
            flags |= bs::k_evaluated | (__builtin_isinf(hv) ? bs::k_dead_end : in_order);
        }
        else
            flags |= in_order;  // waits for its value
        x.a.h[n] = hv;
        x.a.flags[n] = flags;
    }
}

/// The nodes of the other applied rows: stored before, or new in an earlier row.
__global__ void k_old_nodes(Args x)
{
    if (halted(x))
        return;
    MYMYR_FOR_ITEMS(r, x.d.words[k_total])
    {
        u32 p, b;
        if (row_of(x, r, p, b) && r < x.d.steps[b].stop && !x.d.flags[r])
            x.d.node[r] = static_cast<u32>(x.a.table[u64{b} * x.c.H + x.d.slot[r]]) - 1;
    }
}

/// Whether a row may relax a node with these flags.
__device__ __forceinline__ bool relaxes(const Args& x, u8 flags)
{
    const u8 st = flags & bs::k_status_mask;
    const bool policy = x.c.scores == static_cast<u32>(bs::Scores::Policy);
    switch (static_cast<bs::Algorithm>(x.c.algorithm))
    {
        case bs::Algorithm::Beam: return st == bs::k_new && (policy || !(flags & bs::k_candidate));
        case bs::Algorithm::Gbfs: return policy && (st == bs::k_new || st == bs::k_open);
        case bs::Algorithm::Astar: break;
    }
    return st == bs::k_open || (st == bs::k_closed && x.c.reopen);
}

/// The rows that reach a node that they may relax (the row that made it does not): r, its search and the node.
__device__ __forceinline__ bool relaxing(const Args& x, u64 r, u32& b, u64& n)
{
    u32 p;
    if (!row_of(x, r, p, b) || r >= x.d.steps[b].stop || x.d.flags[r])
        return false;
    n = u64{b} * x.c.N + x.d.node[r];
    return relaxes(x, x.a.flags[n]);
}

// The relaxations of a node, reduced: its first row (d.first), the least g of its rows that lower g (d.least, at the
// first row) and the first row that has it (d.arg).
__global__ void k_relax_first(Args x)
{
    if (halted(x))
        return;
    MYMYR_FOR_ITEMS(r, x.d.words[k_total])
    {
        u32 b;
        u64 n;
        if (!relaxing(x, r, b, n))
            continue;
        atomicMax(x.d.first + n, ~static_cast<u32>(r));
        x.d.least[r] = k_max_u64;
        x.d.arg[r] = k_none;
    }
}

__global__ void k_relax_least(Args x)
{
    if (halted(x))
        return;
    MYMYR_FOR_ITEMS(r, x.d.words[k_total])
    {
        u32 b;
        u64 n;
        if (relaxing(x, r, b, n) && x.d.g[r] < x.a.g[n])
            atomicMin(reinterpret_cast<unsigned long long*>(x.d.least + ~x.d.first[n]),
                      static_cast<unsigned long long>(bs::ordered(x.d.g[r])));
    }
}

__global__ void k_relax_arg(Args x)
{
    if (halted(x))
        return;
    MYMYR_FOR_ITEMS(r, x.d.words[k_total])
    {
        u32 b;
        u64 n;
        if (!relaxing(x, r, b, n) || !(x.d.g[r] < x.a.g[n]))
            continue;
        const u32 rep = ~x.d.first[n];
        if (bs::ordered(x.d.g[r]) == x.d.least[rep])
            atomicMin(x.d.arg + rep, static_cast<u32>(r));
    }
}

__global__ void k_relax(Args x)
{
    if (halted(x))
        return;
    const bool beam = x.c.algorithm == static_cast<u32>(bs::Algorithm::Beam);
    const bool astar = x.c.algorithm == static_cast<u32>(bs::Algorithm::Astar);
    const bool policy = x.c.scores == static_cast<u32>(bs::Scores::Policy);
    MYMYR_FOR_ITEMS(r, x.d.words[k_total])
    {
        u32 b;
        u64 n;
        // (only the node's first row writes the node; after it cleared d.first, no other row matches it)
        if (!relaxing(x, r, b, n) || x.d.first[n] != ~static_cast<u32>(r))
            continue;
        const u32 q = x.d.arg[r];
        const u8 flags = x.a.flags[n];
        SearchStep& st = x.d.steps[b];
        auto take = [&](u64 row)
        {
            if (x.c.path_costs && x.a.parent[n] != x.a.frontier[frontier_at(x, b, x.a.succ_parent[row])])
                x.a.path_cost[n] = __builtin_inf();
            link(x, b, n, row);
        };
        auto again = [&]  // a candidate of this layer without a new parent
        {
            if (!(flags & bs::k_candidate))
            {
                x.a.seq[n] = st.gen0 + static_cast<u32>(r - st.first) + 1;
                x.a.flags[n] = static_cast<u8>(flags | bs::k_candidate);
            }
        };
        if (beam)
        {
            // without a policy the first row decides: it makes the state a candidate, which the others pass
            const u64 by = policy ? u64{q} : r;
            if ((!policy || q != k_none) && x.d.g[by] < x.a.g[n])
            {
                take(by);
                x.a.flags[n] = static_cast<u8>(flags | bs::k_candidate);
            }
            else
                again();
        }
        else if (q != k_none)
        {
            if (astar && (flags & bs::k_status_mask) == bs::k_closed)
                atomicAdd(&st.reopen, 1u);
            take(q);
            x.a.flags[n] = static_cast<u8>((flags & ~bs::k_status_mask) | bs::k_open);
        }
        x.d.first[n] = 0;
    }
}

/// The stored state that a row of a search lowered goes to the open list again; A* with max_expanded keeps the entry
/// that it had. A full array gives up the entry of the largest g.
__device__ __forceinline__ void push_stale(const Args& x, u32 b, u32 node)
{
    u32* c = control(x, b);
    const u64 first = u64{b} * x.c.N, n = first + node;
    u32 at = c[bs::k_stale];
    if (at == x.c.N)
    {
        at = 0;
        for (u32 j = 1; j < x.c.N; ++j)
            if (x.a.stale_g[first + j] > x.a.stale_g[first + at])
                at = j;
        if (x.a.g[n] >= x.a.stale_g[first + at])
            return;
    }
    else
        ++c[bs::k_stale];
    x.a.stale_g[first + at] = x.a.g[n];
    x.a.stale_seq[first + at] = x.a.seq[n];
    x.a.stale_node[first + at] = static_cast<i32>(node);
}

__device__ __forceinline__ void lower_path_cost(const Args& x, u64 n, f64 v)
{
    if (v < x.a.path_cost[n])
        x.a.path_cost[n] = v;
}

/// What depends on the order of the parents runs in that order, one thread per search, as the host does it: the
/// replaced open-list entries of A* with max_expanded, and path_cost where a state may get another parent twice or a
/// parent may change within the step (A* with a path_cost).
__global__ void k_in_order(Args x)
{
    if (halted(x))
        return;
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        SearchStep& st = x.d.steps[b];
        if (!st.active)
            continue;
        const u64 first = b * x.c.N;
        for (u32 p = st.begin; p < st.begin + st.np; ++p)
        {
            const u32 from = static_cast<u32>(x.a.offsets[p]);
            const u32 all = static_cast<u32>(x.a.offsets[p + 1]), to = all < st.stop ? all : st.stop;
            const i32 pid = x.a.frontier[frontier_at(x, static_cast<u32>(b), p)];
            bool moved = false;
            for (u32 r = from; r < to; ++r)
            {
                const u64 n = first + x.d.node[r];
                if (x.d.flags[r])  // a new state, linked by this row
                {
                    if (x.c.path_costs)
                        x.a.path_cost[n] = x.a.path_cost[first + pid] + x.d.cost[r];
                    continue;
                }
                if (x.c.path_costs && x.a.parent[n] == pid)
                    lower_path_cost(x, n, x.a.path_cost[first + pid] + x.d.cost[r]);
                const u8 flags = x.a.flags[n], status = flags & bs::k_status_mask;
                if (!(x.d.g[r] < x.a.g[n]) || !(status == bs::k_open || (status == bs::k_closed && x.c.reopen)))
                    continue;
                if (status == bs::k_closed)
                    ++st.reopen;
                else if (x.c.stale && !(flags & bs::k_goal_flag))
                    push_stale(x, static_cast<u32>(b), x.d.node[r]);
                if (x.c.path_costs && x.a.parent[n] != pid)
                {
                    x.a.path_cost[n] = x.a.path_cost[first + pid] + x.d.cost[r];
                    moved = true;
                }
                link(x, static_cast<u32>(b), n, r);
                x.a.flags[n] = static_cast<u8>((flags & ~bs::k_status_mask) | bs::k_open);
            }
            if (moved && !x.c.unit_costs)
                for (u32 r = from; r < to; ++r)
                {
                    const u64 n = first + x.d.node[r];
                    if (x.a.parent[n] == pid)
                        lower_path_cost(x, n, x.a.path_cost[first + pid] + x.d.cost[r]);
                }
        }
    }
}

/// A node's path_cost: that of its parent plus the least cost of the parent's rows to it.
__global__ void k_path_costs(Args x)
{
    if (halted(x))
        return;
    MYMYR_FOR_ITEMS(r, x.d.words[k_total])
    {
        u32 p, b;
        if (!row_of(x, r, p, b) || r >= x.d.steps[b].stop)
            continue;
        const u64 first = u64{b} * x.c.N, n = first + x.d.node[r];
        const i32 pid = x.a.frontier[frontier_at(x, b, p)];
        if (x.a.parent[n] != pid)
            continue;
        const f64 v = x.a.path_cost[first + pid] + x.d.cost[r];
        unsigned long long* at = reinterpret_cast<unsigned long long*>(x.a.path_cost + n);
        unsigned long long old = __ldcg(at);
        while (v < __longlong_as_double(static_cast<long long>(old)))
        {
            const unsigned long long seen =
                atomicCAS(at, old, static_cast<unsigned long long>(__double_as_longlong(v)));
            if (seen == old)
                break;
            old = seen;
        }
    }
}

/// The node of an applied row whose parent is that node's parent: `cheaper` compares these rows.
__device__ __forceinline__ bool of_parent(const Args& x, u64 r, u32& p, u64& n, i32& pid)
{
    u32 b;
    if (!row_of(x, r, p, b) || r >= x.d.steps[b].stop)
        return false;
    n = u64{b} * x.c.N + x.d.node[r];
    pid = x.a.frontier[frontier_at(x, b, p)];
    return x.a.parent[n] == pid;
}

__global__ void k_cheaper_reset(Args x)
{
    if (halted(x))
        return;
    MYMYR_FOR_ITEMS(r, x.d.words[k_total])
    {
        u32 p;
        u64 n;
        i32 pid;
        if (of_parent(x, r, p, n, pid))
            x.a.cheaper[n] = 0x7FFFFFFF;
    }
}

/// `cheaper` of those nodes: 0 where the recorded action has their path_cost, else 1 + the position of the first row
/// that has it.
__global__ void k_cheaper(Args x)
{
    if (halted(x))
        return;
    MYMYR_FOR_ITEMS(r, x.d.words[k_total])
    {
        u32 p;
        u64 n;
        i32 pid;
        if (!of_parent(x, r, p, n, pid))
            continue;
        const u64 parent = n / x.c.N * x.c.N + static_cast<u32>(pid);
        if (x.a.path_cost[parent] + x.d.cost[r] != x.a.path_cost[n])
            continue;
        const i32 position = static_cast<i32>(r - static_cast<u32>(x.a.offsets[p]));
        atomicMin(x.a.cheaper + n, position == x.a.index[n] ? 0 : position + 1);
    }
}

__global__ void k_end_step(Args x)
{
    if (halted(x))
        return;
    const bool gbfs = x.c.algorithm == static_cast<u32>(bs::Algorithm::Gbfs);
    const bool scored = x.c.scores != static_cast<u32>(bs::Scores::State);
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        u32* c = control(x, static_cast<u32>(b));
        const SearchStep& st = x.d.steps[b];
        const Outcome outcome = st.active ? static_cast<Outcome>(st.outcome) : Outcome::None;
        if (scored)
            c[bs::k_batch_take] = 0;
        if (st.active)
        {
            c[bs::k_expanded] += st.np;
            c[bs::k_frontier_next] += st.np;
            c[bs::k_generated] += st.stop - st.first + (outcome == Outcome::Negative);
            c[bs::k_nodes] += st.added;
            c[bs::k_reopened] += st.reopen;
            if (scored)
                c[bs::k_evaluations] += st.np;
            // GBFS keeps the goal that it generated first; a beam goal ends the search
            if (st.goal_row != k_none && st.goal_row < st.stop &&
                (outcome == Outcome::Solved || (gbfs && static_cast<i32>(c[bs::k_goal_node]) < 0)))
                c[bs::k_goal_node] = x.d.node[st.goal_row];
        }
        switch (outcome)
        {
            case Outcome::BadValue: fail(c, bs::Failure::Value); continue;  // no fail_next, no pending
            case Outcome::Negative: fail(c, bs::Failure::NegativeCost); break;
            case Outcome::Full: finish(c, SearchStatus::OutOfStates); break;
            case Outcome::Solved: finish(c, SearchStatus::Solved); break;
            case Outcome::None:
                if (running(c) && c[bs::k_fail_next])
                    fail(c, static_cast<bs::Failure>(c[bs::k_fail_next]));
                break;
        }
        if (scored)
        {
            c[bs::k_fail_next] = 0;
            if (st.active)
                c[bs::k_pending] = c[bs::k_nodes];
        }
    }
}

// ------------------------------------------------------------------------------------------------ IW lookahead

__device__ __forceinline__ bool expandable(const Args& x, u64 n)
{
    return !(x.c.root_successors && x.a.pruned[n]) && static_cast<u32>(x.a.depth[n]) < x.c.max_depth;
}

/// The searches of start rows in device memory: cleared, and node 0, the task id and the goal masks written; d.invalid
/// marks an unknown instance (the goals' evaluation then adds the status of the row).
__global__ void k_iw_rows(Args x, StartRows from)
{
    const u32 b = blockIdx.x, t = threadIdx.x;
    u32* c = control(x, b);
    const u32 N = x.c.N, R = x.c.R, L = x.c.L, K = x.c.K, W = x.c.W;
    const u64 first = u64{b} * N;
    const u32 used = c[bs::k_nodes];
    __syncthreads();
    // (the arrays of a first call may hold anything)
    for (u64 i = t; i < (used ? used : N); i += k_block)
    {
        const u64 n = first + i;
        for (u32 w = 0; w < R; ++w)
            x.a.states[n * R + w] = 0;
        x.a.parent[n] = -1;
        x.a.index[n] = 0;
        x.a.schema[n] = 0;
        for (u32 l = 0; l < L; ++l)
            x.a.binding[n * L + l] = 0;
        x.a.depth[n] = 0;
        x.a.flags[n] = 0;
        if (x.c.root_successors)
            x.a.pruned[n] = 0;
    }
    if (used && x.c.root_successors)
        for (u64 i = t; i < x.c.H; i += k_block)
            x.a.table[u64{b} * x.c.H + i] = 0;
    for (u32 k = t; k < K; k += k_block)
        x.a.frontier[u64{b} * K + k] = 0;
    for (u32 w = t; w < W; w += k_block)
    {
        const bool given = from.goal_pos && w < from.goal_words;
        x.a.goal_pos[u64{b} * W + w] = given ? from.goal_pos[u64{b} * from.goal_words + w] : 0;
        x.a.goal_neg[u64{b} * W + w] = given ? from.goal_neg[u64{b} * from.goal_words + w] : 0;
    }
    __syncthreads();
    if (t != 0)
        return;
    const i32 id = from.task_ids ? from.task_ids[b] : 0;
    const bool known = id >= 0 && static_cast<u32>(id) < x.t.instances && x.t.bits[id];
    const u32 instance = known ? static_cast<u32>(id) : x.a.pad_instance;
    x.a.task_ids[b] = static_cast<i32>(instance);
    x.d.invalid[b] = known ? 0 : rl::k_row_task_id;
    u64* root = x.a.states + first * R;
    if (!known || !from.states)
        copy_words(root, x.t.initial_rows + u64{instance} * R, R);
    else
    {
        const u64* row = from.states + u64{b} * (from.words + x.c.NN);
        for (u32 w = 0; w < W; ++w)
            root[w] = w < from.words ? row[w] : 0;
        for (u32 w = 0; w < x.c.NN; ++w)
            root[W + w] = row[from.words + w];
    }
}

/// The searches of the rows of k_iw_rows: node 0 and the control words. d.holds: the start satisfies its goal;
/// `status`: the status of its row (rl::RowStatus).
__global__ void k_iw_root(Args x, u32 has_goals, const u8* status)
{
    const u32 N = x.c.N, R = x.c.R, L = x.c.L, W = x.c.W;
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        u32* c = control(x, static_cast<u32>(b));
        const u64 first = b * N;
        const bool invalid = x.d.invalid[b] || status[b];
        u64* root = x.a.states + first * R;
        if (invalid)
        {
            x.a.task_ids[b] = static_cast<i32>(x.a.pad_instance);
            copy_words(root, x.t.initial_rows + u64{x.a.pad_instance} * R, R);
            for (u32 w = 0; w < W; ++w)
                x.a.goal_pos[b * W + w] = x.a.goal_neg[b * W + w] = 0;
        }
        const u32 task = static_cast<u32>(x.a.task_ids[b]);
        const bool unsatisfiable = !has_goals && (x.t.bits[task] & 2);
        const bool goal = !invalid && x.d.holds[b] && !unsatisfiable;
        x.a.has_goals[b] = has_goals;
        for (u32 w = 0; w < bs::k_control_words; ++w)
            c[w] = 0;
        c[bs::k_nodes] = 1;
        c[bs::k_goal_node] = static_cast<u32>(goal ? 0 : -1);
        if (invalid)
        {
            c[bs::k_status] = bs::status_code(SearchStatus::Failed);
            c[bs::k_reason] = static_cast<u32>(bs::Failure::Start);
        }
        else if (unsatisfiable && x.c.stop_at_goal)
            c[bs::k_status] = bs::status_code(SearchStatus::Unsolvable);
        x.a.parent[first] = x.a.index[first] = x.a.schema[first] = -1;
        for (u32 l = 0; l < L; ++l)
            x.a.binding[first * L + l] = -1;
        x.a.depth[first] = 0;
        x.a.flags[first] = goal ? bs::k_node_goal : u8{0};
        if (x.c.root_successors)
        {
            x.a.pruned[first] = 0;
            const u64 h = bs::row_hash(root, R);
            x.a.table[b * x.c.H + (h & (x.c.H - 1))] = bs::table_slot(h, 0);
        }
        copy_words(x.a.seen + b * W, root, W);
    }
}

/// The next nodes of the searches that run and whose selected nodes are all expanded, or their end: one block per
/// search (HostBatchSearch::Impl::select_nodes).
__global__ void k_iw_select(Args x)
{
    using Scan = cub::BlockScan<u32, k_block>;
    __shared__ typename Scan::TempStorage temp;
    const u32 b = blockIdx.x, t = threadIdx.x;
    u32* c = control(x, b);
    const bool selects = !halted(x) && running(c) && c[bs::k_frontier_next] == c[bs::k_frontier_count];
    const i32 goal = static_cast<i32>(c[bs::k_goal_node]);
    const bool cut_at_goal = x.c.stop_at_goal && goal >= 0;
    const u32 cut = cut_at_goal ? static_cast<u32>(goal) : c[bs::k_nodes], popped = c[bs::k_pending];
    __syncthreads();
    if (!selects)
        return;
    const u64 first = u64{b} * x.c.N;
    const u32 K = x.c.K;
    u32 taken = 0;
    for (u32 base = popped; base < cut && taken < K; base += k_block)
    {
        const u32 i = base + t, eligible = i < cut && expandable(x, first + i);
        u32 before = 0, more = 0;
        Scan(temp).ExclusiveSum(eligible, before, more);
        if (eligible && taken + before < K)
            x.a.frontier[u64{b} * K + taken + before] = static_cast<i32>(i);
        taken = taken + more < K ? taken + more : K;
        __syncthreads();
    }
    if (taken == 0)
        for (u32 i = popped + t; i < cut; i += k_block)
            x.a.flags[first + i] |= bs::k_node_skipped;
    __syncthreads();
    if (t != 0)
        return;
    c[bs::k_frontier_count] = taken;
    c[bs::k_frontier_next] = 0;
    if (taken)
        return;
    if (cut > popped)
    {
        c[bs::k_expanded] += cut - popped;
        c[bs::k_pending] = cut;
    }
    finish(c, cut_at_goal ? SearchStatus::Solved : SearchStatus::Exhausted);
}

/// The search of row r and its parent in the batch; false for a row that the step does not apply.
__device__ __forceinline__ bool iw_row(const Args& x, u64 r, u32& p, u32& b)
{
    if (r >= x.d.words[k_total])
        return false;
    p = static_cast<u32>(x.a.succ_parent[r]);
    b = static_cast<u32>(x.a.parent_search[p]);
    const SearchStep& st = x.d.steps[b];
    return st.active && p - st.begin < st.take && r < st.end;
}

/// Whether parent p of search b is its start, whose successors the root rule takes (root_successors).
__device__ __forceinline__ bool from_start(const Args& x, u32 b, u32 p)
{
    return x.c.root_successors && x.a.frontier[frontier_at(x, b, p)] == 0;
}

/// The position of the lowest bit of a word that is not zero.
__device__ __forceinline__ u32 lowest_bit(u64 word)
{
    return static_cast<u32>(__ffsll(static_cast<long long>(word)) - 1);
}

/// The rows of the start's successors into the table, and per atom that no node has the first row that has it.
__global__ void k_iw_rows_in(Args x)
{
    if (halted(x))
        return;
    const u32 W = x.c.W;
    MYMYR_FOR_ITEMS(r, x.d.words[k_total])
    {
        u32 p, b;
        if (!iw_row(x, r, p, b))
            continue;
        if (from_start(x, b, p))
            insert_row(x, b, r);
        const u64* row = x.a.succ + r * x.c.R;
        const u64* seen = x.a.seen + u64{b} * W;
        u32* first = x.d.atoms + u64{b} * 64 * W;
        for (u32 w = 0; w < W; ++w)
            for (u64 atoms = row[w] & ~seen[w]; atoms; atoms &= atoms - 1)
                atomicMax(first + 64 * w + lowest_bit(atoms), ~static_cast<u32>(r));
    }
}

/// The rows that become nodes: a row is novel if it is the first one with an atom that no node has, which is the
/// sequential rule; a successor of the start (root_successors) becomes a node if it is the first of its state.
__global__ void k_iw_admit(Args x)
{
    const bool stop = halted(x);
    const u32 W = x.c.W;
    MYMYR_FOR_ITEMS(r, u64{x.c.M} + 1)
    {
        u32 p, b, admitted = 0;
        if (!stop && iw_row(x, r, p, b))
        {
            const u64* row = x.a.succ + r * x.c.R;
            const u64* seen = x.a.seen + u64{b} * W;
            const u32* first = x.d.atoms + u64{b} * 64 * W;
            bool novel = false;
            for (u32 w = 0; w < W && !novel; ++w)
                for (u64 atoms = row[w] & ~seen[w]; atoms && !novel; atoms &= atoms - 1)
                    novel = first[64 * w + lowest_bit(atoms)] == ~static_cast<u32>(r);
            admitted = from_start(x, b, p) ? first_of_state(x, b, r) : novel;
            if (admitted)
            {
                x.d.goal[r] = is_goal(x, b, r);
                x.d.node[r] = novel;
            }
        }
        x.d.flags[r] = admitted;
    }
}

__global__ void k_iw_outcomes(Args x)
{
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        SearchStep& st = x.d.steps[b];
        if (!st.active)
            continue;
        const bool full = st.full != k_none;
        st.outcome = static_cast<u32>(full ? Outcome::Full : Outcome::None);
        st.stop = full ? st.full + 1 : st.end;
        st.np = full ? static_cast<u32>(x.a.succ_parent[st.full]) - st.begin + 1 : st.take;
        st.added = st.nodes0 < x.c.N ? x.d.rank[st.stop] - x.d.rank[st.first] : 0;
    }
}

/// The new nodes, and their atoms.
__global__ void k_iw_nodes(Args x)
{
    if (halted(x))
        return;
    const u32 R = x.c.R, L = x.c.L, W = x.c.W;
    MYMYR_FOR_ITEMS(r, x.d.words[k_total])
    {
        if (!x.d.flags[r])
            continue;
        const u32 p = static_cast<u32>(x.a.succ_parent[r]);
        const u32 b = static_cast<u32>(x.a.parent_search[p]);
        const SearchStep& st = x.d.steps[b];
        if (r >= st.stop || st.nodes0 >= x.c.N)
            continue;
        const u32 node = st.nodes0 + (x.d.rank[r] - x.d.rank[st.first]);
        const u64 first = u64{b} * x.c.N, n = first + node;
        const u64* row = x.a.succ + r * R;
        const i32 parent = x.a.frontier[frontier_at(x, b, p)];
        copy_words(x.a.states + n * R, row, R);
        x.a.parent[n] = parent;
        x.a.schema[n] = x.a.succ_schema[r];
        for (u32 l = 0; l < L; ++l)
            x.a.binding[n * L + l] = x.a.succ_binding[r * L + l];
        x.a.index[n] = static_cast<i32>(r - static_cast<u32>(x.a.offsets[p]));
        x.a.depth[n] = x.a.depth[first + parent] + 1;
        if (from_start(x, b, p))
        {
            x.a.table[u64{b} * x.c.H + x.d.slot[r]] = bs::table_slot(bs::row_hash(row, R), node);
            x.a.pruned[n] = !x.d.node[r];
        }
        unsigned long long* seen = reinterpret_cast<unsigned long long*>(x.a.seen + u64{b} * W);
        for (u32 w = 0; w < W; ++w)
            if (row[w])
                atomicOr(seen + w, static_cast<unsigned long long>(row[w]));
        x.a.flags[n] = x.d.goal[r] ? bs::k_node_goal : u8{0};
        x.d.node[r] = node;
    }
}

/// Ends the step of each search: its counts, the flags of the nodes that it popped, its first goal node and its end.
/// One block per search.
__global__ void k_iw_end(Args x)
{
    if (halted(x))
        return;
    const u32 b = blockIdx.x, t = threadIdx.x;
    u32* c = control(x, b);
    const SearchStep& st = x.d.steps[b];
    if (st.active && st.np)  // the nodes up to the last expanded parent are popped
    {
        const u64 first = u64{b} * x.c.N;
        const u32 last = static_cast<u32>(x.a.frontier[u64{b} * x.c.K + c[bs::k_frontier_next] + st.np - 1]);
        const u32 popped = c[bs::k_pending];
        for (u32 i = popped + t; i <= last; i += k_block)
            x.a.flags[first + i] |= expandable(x, first + i) ? bs::k_node_expanded : bs::k_node_skipped;
        __syncthreads();
        if (t == 0)
        {
            c[bs::k_expanded] += last + 1 - popped;
            c[bs::k_pending] = last + 1;
        }
    }
    __syncthreads();
    if (t != 0 || !st.active)
        return;
    c[bs::k_frontier_next] += st.np;
    c[bs::k_generated] += st.stop - st.first;
    c[bs::k_nodes] += st.added;
    if (st.goal_row != k_none && st.goal_row < st.stop && st.nodes0 < x.c.N &&
        static_cast<i32>(c[bs::k_goal_node]) < 0)
        c[bs::k_goal_node] = x.d.node[st.goal_row];
    if (st.outcome == static_cast<u32>(Outcome::Full))
        finish(c, SearchStatus::OutOfStates);
    else if (running(c) && c[bs::k_fail_next])
        fail(c, static_cast<bs::Failure>(c[bs::k_fail_next]));
}

// ------------------------------------------------------------------------------------------------ the batch of states

__global__ void k_want_values(Args x)
{
    MYMYR_FOR_ITEMS(b, u64{x.a.searches} + 1)
    {
        u32 want = 0;
        if (b < x.a.searches && !halted(x))
        {
            const u32* c = control(x, static_cast<u32>(b));
            if (running(c) && c[bs::k_frontier_next] == c[bs::k_frontier_count] && !c[bs::k_cut])
                want = valued_end(x, c) - c[bs::k_pending];
        }
        x.d.want[b] = want;
    }
}

__global__ void k_assign_values(Args x)
{
    if (halted(x))
        return;
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        u32* c = control(x, static_cast<u32>(b));
        const u32 E = x.c.E, begin = x.d.begins[b] < E ? x.d.begins[b] : E, want = x.d.want[b];
        c[bs::k_batch_begin] = begin;
        c[bs::k_batch_take] = want < E - begin ? want : E - begin;
        if (b + 1 == x.a.searches)
        {
            const u32 total = x.d.begins[b + 1] < E ? x.d.begins[b + 1] : E;
            x.a.count[0] = static_cast<i32>(total);
            x.a.batch_control[bs::k_rows] = total;
        }
    }
}

__global__ void k_copy_values(Args x)
{
    const u32 b = blockIdx.x;
    if (halted(x))
        return;
    const u32* c = control(x, b);
    const u32 begin = c[bs::k_batch_begin], take = c[bs::k_batch_take], R = x.c.R;
    for (u32 i = threadIdx.x; i < take; i += k_block)
    {
        copy_words(x.a.batch_states + u64{begin + i} * R,
                   x.a.states + (u64{b} * x.c.N + c[bs::k_pending] + i) * R, R);
        x.a.batch_task_ids[begin + i] = x.a.task_ids[b];
        x.a.batch_search[begin + i] = static_cast<i32>(b);
    }
}

__global__ void k_pad_values(Args x)
{
    if (halted(x))
        return;
    const u32 rows = static_cast<u32>(x.a.count[0]);
    MYMYR_FOR_ITEMS(i, x.c.E)
    {
        if (i >= rows)
            pad_row(x, x.a.batch_states, x.a.batch_task_ids, x.a.batch_search, i);
    }
}

__global__ void k_clear_running(Args x)
{
    if (!halted(x))
        x.a.batch_control[bs::k_running] = 0;
}

__global__ void k_count_running(Args x)
{
    if (halted(x))
        return;
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        if (running(control(x, static_cast<u32>(b))))
            atomicAdd(x.a.batch_control + bs::k_running, 1u);
    }
}

// ------------------------------------------------------------------------------------------------ supply

__global__ void k_halt(Args x, const i64* overflow)
{
    if (overflow && *overflow != 0)
        x.a.batch_control[bs::k_halted] = 1;
}

__global__ void k_value_search(Args x)
{
    const bool stop = halted(x);
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        const u32* c = control(x, static_cast<u32>(b));
        SearchStep st{};
        st.begin = c[bs::k_batch_begin];
        st.take = c[bs::k_batch_take];
        st.active = !stop && running(c) && st.take > 0;
        st.bad = k_none;  // the first bad value of the search, counted from its first row
        x.d.steps[b] = st;
    }
}

__global__ void k_bad_values(Args x, const f32* values)
{
    if (halted(x))
        return;
    MYMYR_FOR_ITEMS(i, static_cast<u32>(x.a.count[0]))
    {
        SearchStep& st = x.d.steps[x.a.batch_search[i]];
        if (st.active && i - st.begin < st.take && !(values[i] >= 0))
            atomicMin(&st.bad, static_cast<u32>(i - st.begin));
    }
}

__global__ void k_take_values(Args x, const f32* values)
{
    if (halted(x))
        return;
    MYMYR_FOR_ITEMS(i, static_cast<u32>(x.a.count[0]))
    {
        const u32 b = static_cast<u32>(x.a.batch_search[i]);
        const SearchStep& st = x.d.steps[b];
        const u32 j = static_cast<u32>(i) - st.begin;
        if (!st.active || j >= st.take || j >= st.bad)
            continue;
        const u64 node = u64{b} * x.c.N + control(x, b)[bs::k_pending] + j;
        const f32 v = values[i];
        u8 flags = x.a.flags[node] | bs::k_evaluated;
        x.a.h[node] = v;
        if (__builtin_isinf(v))
            flags = static_cast<u8>((flags & ~(bs::k_status_mask | bs::k_candidate)) | bs::k_dead_end);
        x.a.flags[node] = flags;
    }
}

__global__ void k_end_values(Args x)
{
    if (halted(x))
        return;
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        u32* c = control(x, static_cast<u32>(b));
        const SearchStep& st = x.d.steps[b];
        c[bs::k_batch_take] = 0;
        if (!st.active)
            continue;
        const bool bad = st.bad < st.take;
        c[bs::k_evaluations] += bad ? st.bad : st.take;
        if (bad)
        {
            fail(c, bs::Failure::Value);
            continue;
        }
        const u32 first = c[bs::k_pending];
        c[bs::k_pending] = first + st.take;
        if (first == 0 && (x.a.flags[b * x.c.N] & bs::k_status_mask) == bs::k_dead_end)
            finish(c, SearchStatus::Unsolvable);
    }
}

// ------------------------------------------------------------------------------------------------ paths, widths

__global__ void k_paths(Args x, const i32* node, u32 steps, i32* schema, i32* binding, i32* index, i32* length,
                        i32* replaced)
{
    const u32 L = x.c.L;
    MYMYR_FOR_ITEMS(b, x.a.searches)
    {
        const u64 first = b * x.c.N, out = b * steps;
        const i32 to = node[b];
        u32 len = 0;
        const bool known = to >= 0 && static_cast<u32>(to) < control(x, static_cast<u32>(b))[bs::k_nodes];
        if (known)  // (a path has at most N nodes: the walk ends also over arrays that hold no tree)
            for (i32 v = to; len < x.c.N && x.a.parent[first + v] >= 0; v = x.a.parent[first + v])
                ++len;
        length[b] = static_cast<i32>(len);
        for (u32 k = 0; k < steps; ++k)
        {
            schema[out + k] = -1;
            index[out + k] = -1;
            if (replaced)
                replaced[out + k] = -1;
            for (u32 l = 0; l < L; ++l)
                binding[(out + k) * L + l] = -1;
        }
        u32 k = len;
        if (known)
            for (i32 v = to; k != 0 && x.a.parent[first + v] >= 0; v = x.a.parent[first + v])
            {
                if (--k >= steps)
                    continue;
                const u64 n = first + v;
                schema[out + k] = x.a.schema[n];
                index[out + k] = x.a.index[n];
                for (u32 l = 0; l < L; ++l)
                    binding[(out + k) * L + l] = x.a.binding[n * L + l];
                if (replaced && x.c.cheaper)
                    replaced[out + k] = x.a.cheaper[n] - 1;
            }
    }
}

__global__ void k_widen(Args x, const u64* in, u32 numeric_words)
{
    if (halted(x))
        return;
    const u32 used = x.d.words[k_used], words = x.c.W, width = words + numeric_words;
    const u32 all = used ? static_cast<u32>(x.a.offsets[used]) : 0;
    MYMYR_FOR_ITEMS(r, all < x.c.M ? all : x.c.M)
    {
        u64* to = x.a.succ + r * x.c.R;
        for (u32 w = 0; w < x.c.R; ++w)
            to[w] = 0;
        copy_words(to, in + r * width, words);
        copy_words(to + words, in + r * width + words, numeric_words);
    }
}

#undef MYMYR_FOR_ITEMS

cudaError_t scan(const Args& x, const u32* in, u32* out, u64 n, cudaStream_t s)
{
    size_t bytes = x.d.scan_bytes;
    return cub::DeviceScan::ExclusiveSum(x.d.scan, bytes, in, out, n, s);
}
}  // namespace

u64 scan_bytes(u64 n)
{
    size_t bytes = 0;
    const u32* in = nullptr;
    u32* out = nullptr;
    if (cub::DeviceScan::ExclusiveSum(nullptr, bytes, in, out, n) != cudaSuccess)
        return 0;
    return bytes;
}

#define MYMYR_LAUNCH(...)                        \
    do                                           \
    {                                            \
        __VA_ARGS__;                             \
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) \
            return e;                            \
    } while (false)

cudaError_t launch_init(const Args& x, const Starts& from, cudaStream_t s)
{
    if (x.a.searches)
        MYMYR_LAUNCH(k_init<<<x.a.searches, k_block, 0, s>>>(x, from));
    MYMYR_LAUNCH(k_init_set<<<1, 1, 0, s>>>(x));
    if (x.a.searches && x.c.algorithm == static_cast<u32>(bs::Algorithm::Iw))
        MYMYR_LAUNCH(k_iw_select<<<x.a.searches, k_block, 0, s>>>(x));
    return launch_count_running(x, s);
}

cudaError_t launch_init_set(const Args& x, cudaStream_t s)
{
    MYMYR_LAUNCH(k_init_set<<<1, 1, 0, s>>>(x));
    return cudaSuccess;
}

cudaError_t launch_iw_rows(const Args& x, const StartRows& from, cudaStream_t s)
{
    if (x.a.searches)
        MYMYR_LAUNCH(k_iw_rows<<<x.a.searches, k_block, 0, s>>>(x, from));
    return cudaSuccess;
}

cudaError_t launch_iw_start(const Args& x, bool has_goals, cudaStream_t s)
{
    if (x.a.searches)
        MYMYR_LAUNCH(k_iw_root<<<grid_for(x.a.searches), k_block, 0, s>>>(x, has_goals, x.d.row_status));
    MYMYR_LAUNCH(k_init_set<<<1, 1, 0, s>>>(x));
    if (x.a.searches)
        MYMYR_LAUNCH(k_iw_select<<<x.a.searches, k_block, 0, s>>>(x));
    return launch_count_running(x, s);
}

cudaError_t launch_iw_apply(const Args& x, cudaStream_t s)
{
    const unsigned rows = grid_for(x.c.M), rows1 = grid_for(u64{x.c.M} + 1), searches = grid_for(x.a.searches);
    MYMYR_LAUNCH(k_scratch_control<<<1, 1, 0, s>>>(x));
    MYMYR_LAUNCH(k_apply_search<<<searches, k_block, 0, s>>>(x));
    if (const cudaError_t e = cudaMemsetAsync(x.d.atoms, 0, u64{x.a.searches} * 64 * x.c.W * sizeof(u32), s);
        e != cudaSuccess)
        return e;
    MYMYR_LAUNCH(k_iw_rows_in<<<rows, k_block, 0, s>>>(x));
    MYMYR_LAUNCH(k_iw_admit<<<rows1, k_block, 0, s>>>(x));
    if (const cudaError_t e = scan(x, x.d.flags, x.d.rank, u64{x.c.M} + 1, s); e != cudaSuccess)
        return e;
    MYMYR_LAUNCH(k_events<<<searches, k_block, 0, s>>>(x));
    MYMYR_LAUNCH(k_goal_rows<<<rows, k_block, 0, s>>>(x));
    MYMYR_LAUNCH(k_iw_outcomes<<<searches, k_block, 0, s>>>(x));
    MYMYR_LAUNCH(k_iw_nodes<<<rows, k_block, 0, s>>>(x));
    if (x.a.searches)
    {
        MYMYR_LAUNCH(k_iw_end<<<x.a.searches, k_block, 0, s>>>(x));
        MYMYR_LAUNCH(k_iw_select<<<x.a.searches, k_block, 0, s>>>(x));
    }
    return cudaSuccess;
}

cudaError_t launch_begin(const Args& x, cudaStream_t s)
{
    k_begin<<<1, 1, 0, s>>>(x);
    return cudaGetLastError();
}

cudaError_t launch_select(const Args& x, cudaStream_t s)
{
    if (!x.a.searches)
        return cudaSuccess;
    if (x.c.K <= k_block)
        k_select<2><<<x.a.searches, k_block, 0, s>>>(x);
    else
        k_select<5><<<x.a.searches, k_block, 0, s>>>(x);
    return cudaGetLastError();
}

cudaError_t launch_compact_stale(const Args& x, cudaStream_t s)
{
    k_compact_stale<<<grid_for(x.a.searches), k_block, 0, s>>>(x);
    return cudaGetLastError();
}

cudaError_t launch_gather(const Args& x, cudaStream_t s)
{
    const u64 n = u64{x.a.searches} + 1;
    MYMYR_LAUNCH(k_want_parents<<<grid_for(n), k_block, 0, s>>>(x));
    if (const cudaError_t e = scan(x, x.d.want, x.d.begins, n, s); e != cudaSuccess)
        return e;
    MYMYR_LAUNCH(k_assign_parents<<<grid_for(x.a.searches), k_block, 0, s>>>(x));
    if (x.a.searches)
        MYMYR_LAUNCH(k_copy_parents<<<x.a.searches, k_block, 0, s>>>(x));
    return cudaSuccess;
}

cudaError_t launch_no_rows(const Args& x, cudaStream_t s)
{
    k_no_rows<<<1, 1, 0, s>>>(x);
    return cudaGetLastError();
}

cudaError_t launch_numeric_failures(const Args& x, cudaStream_t s)
{
    MYMYR_LAUNCH(k_numeric_failures<<<grid_for(x.a.searches), k_block, 0, s>>>(x));
    return cudaSuccess;
}

cudaError_t launch_accept(const Args& x, cudaStream_t s)
{
    MYMYR_LAUNCH(k_fit_parents<<<1, 1, 0, s>>>(x));
    MYMYR_LAUNCH(k_accept<<<grid_for(x.a.searches), k_block, 0, s>>>(x));
    return cudaSuccess;
}

cudaError_t launch_action_batch(const Args& x, cudaStream_t s)
{
    MYMYR_LAUNCH(k_batch_rows<<<1, 1, 0, s>>>(x));
    MYMYR_LAUNCH(k_action_rows<<<grid_for(x.c.M > x.c.P ? x.c.M : x.c.P), k_block, 0, s>>>(x));
    return cudaSuccess;
}

cudaError_t launch_apply(const Args& x, const f32* values, cudaStream_t s)
{
    const unsigned rows = grid_for(x.c.M), rows1 = grid_for(u64{x.c.M} + 1), searches = grid_for(x.a.searches);
    const u64 n = u64{x.c.M} + 1;
    if (!values)
        MYMYR_LAUNCH(k_scratch_control<<<1, 1, 0, s>>>(x));
    MYMYR_LAUNCH(k_apply_search<<<searches, k_block, 0, s>>>(x));
    MYMYR_LAUNCH(k_rows_in<<<rows, k_block, 0, s>>>(x, values));
    MYMYR_LAUNCH(k_winners<<<rows1, k_block, 0, s>>>(x));
    if (const cudaError_t e = scan(x, x.d.flags, x.d.rank, n, s); e != cudaSuccess)
        return e;
    MYMYR_LAUNCH(k_events<<<searches, k_block, 0, s>>>(x));
    MYMYR_LAUNCH(k_goal_rows<<<rows, k_block, 0, s>>>(x));
    MYMYR_LAUNCH(k_outcomes<<<searches, k_block, 0, s>>>(x));
    MYMYR_LAUNCH(k_new_nodes<<<rows, k_block, 0, s>>>(x, values));
    MYMYR_LAUNCH(k_old_nodes<<<rows, k_block, 0, s>>>(x));
    const bool policy = x.c.scores == static_cast<u32>(bs::Scores::Policy);
    const bool astar = x.c.algorithm == static_cast<u32>(bs::Algorithm::Astar);
    if (x.c.stale || (astar && x.c.path_costs))
        MYMYR_LAUNCH(k_in_order<<<searches, k_block, 0, s>>>(x));
    else
    {
        if (x.c.algorithm != static_cast<u32>(bs::Algorithm::Gbfs) || policy)
        {
            MYMYR_LAUNCH(k_relax_first<<<rows, k_block, 0, s>>>(x));
            MYMYR_LAUNCH(k_relax_least<<<rows, k_block, 0, s>>>(x));
            MYMYR_LAUNCH(k_relax_arg<<<rows, k_block, 0, s>>>(x));
            MYMYR_LAUNCH(k_relax<<<rows, k_block, 0, s>>>(x));
        }
        if (x.c.path_costs)
            MYMYR_LAUNCH(k_path_costs<<<rows, k_block, 0, s>>>(x));
        if (x.c.cheaper)
        {
            MYMYR_LAUNCH(k_cheaper_reset<<<rows, k_block, 0, s>>>(x));
            MYMYR_LAUNCH(k_cheaper<<<rows, k_block, 0, s>>>(x));
        }
    }
    MYMYR_LAUNCH(k_end_step<<<searches, k_block, 0, s>>>(x));
    return cudaSuccess;
}

cudaError_t launch_collect(const Args& x, cudaStream_t s)
{
    const u64 n = u64{x.a.searches} + 1;
    MYMYR_LAUNCH(k_want_values<<<grid_for(n), k_block, 0, s>>>(x));
    if (const cudaError_t e = scan(x, x.d.want, x.d.begins, n, s); e != cudaSuccess)
        return e;
    MYMYR_LAUNCH(k_assign_values<<<grid_for(x.a.searches), k_block, 0, s>>>(x));
    if (x.a.searches)
        MYMYR_LAUNCH(k_copy_values<<<x.a.searches, k_block, 0, s>>>(x));
    MYMYR_LAUNCH(k_pad_values<<<grid_for(x.c.E), k_block, 0, s>>>(x));
    return cudaSuccess;
}

cudaError_t launch_count_running(const Args& x, cudaStream_t s)
{
    MYMYR_LAUNCH(k_clear_running<<<1, 1, 0, s>>>(x));
    MYMYR_LAUNCH(k_count_running<<<grid_for(x.a.searches), k_block, 0, s>>>(x));
    return cudaSuccess;
}

cudaError_t launch_halt(const Args& x, const i64* overflow, cudaStream_t s)
{
    k_halt<<<1, 1, 0, s>>>(x, overflow);
    return cudaGetLastError();
}

cudaError_t launch_supply_state(const Args& x, const f32* values, cudaStream_t s)
{
    const unsigned rows = grid_for(x.c.E), searches = grid_for(x.a.searches);
    MYMYR_LAUNCH(k_value_search<<<searches, k_block, 0, s>>>(x));
    MYMYR_LAUNCH(k_bad_values<<<rows, k_block, 0, s>>>(x, values));
    MYMYR_LAUNCH(k_take_values<<<rows, k_block, 0, s>>>(x, values));
    MYMYR_LAUNCH(k_end_values<<<searches, k_block, 0, s>>>(x));
    return cudaSuccess;
}

cudaError_t launch_paths(const Args& x, const i32* node, u32 steps, i32* schema, i32* binding, i32* index, i32* length,
                         i32* replaced, cudaStream_t s)
{
    k_paths<<<grid_for(x.a.searches), k_block, 0, s>>>(x, node, steps, schema, binding, index, length, replaced);
    return cudaGetLastError();
}

cudaError_t launch_widen(const Args& x, const u64* in, u32 numeric_words, cudaStream_t s)
{
    k_widen<<<grid_for(x.c.M), k_block, 0, s>>>(x, in, numeric_words);
    return cudaGetLastError();
}
}  // namespace mymyr::cuda::searchk
