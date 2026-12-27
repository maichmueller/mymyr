// LM-cut of one state per thread (hk::LmCut in heuristics_kernels.hpp), the algorithm of
// src/mymyr/heuristics/lm_cut.cpp step by step, and its kernels for DeviceHeuristic and for the rows of many
// instances. Compiled by nvcc as C++23; includes only the device-code subset.

#include "row_heuristic_kernels.hpp"

#include "mymyr/cuda/heuristics_kernels.hpp"
#include "mymyr/rl/row_status.hpp"

namespace mymyr::cuda::hk
{
namespace
{
// bits of a proposition's flags: its zone, then marks
constexpr u32 k_zone = 3, k_in_goal_zone = 1, k_before_goal_zone = 2;
constexpr u32 k_queued = 4, k_in_goal = 8, k_state_false = 16, k_goal_mark = 32;

/// An array of a lane: the lanes of a slice are interleaved word by word.
struct Lane
{
    u32* p = nullptr;
    u32 stride = 1;
    __device__ __forceinline__ u32& operator[](u32 i) const { return p[u64{i} * stride]; }
};

struct Scratch
{
    Lane cost, flags, queue, state, goal, frames, supp, supp_cost, cut, rem, marks;
};

/// The arrays of the lane whose first word is `base` (the layout of lm_cut_words).
__device__ Scratch carve(u32* base, u32 stride, const LmCut& r)
{
    Scratch a;
    u64 at = 0;
    const auto take = [&](Lane& l, u64 n)
    {
        l = {base + at * stride, stride};
        at += n;
    };
    const u64 NP = u64{r.P} + 2;
    take(a.cost, NP);
    take(a.flags, NP);
    take(a.queue, NP);
    take(a.state, NP);
    take(a.goal, NP);
    take(a.frames, 2 * NP);
    take(a.supp, u64{r.O} + 1);
    take(a.supp_cost, u64{r.O} + 1);
    take(a.cut, r.O);
    take(a.rem, r.GA);
    take(a.marks, (u64{r.GA} + 31) / 32);
    return a;
}

/// One evaluation: the operators, the lane's arrays and the worklist of the propositions whose cost dropped.
struct LmCutRun
{
    const LmCut& r;
    Scratch a;
    u32 NP, init, G, GO;
    u32 ns = 0;  // propositions of the state
    u32 ng = 0;  // propositions of the goal
    u32 qh = 0, qt = 0, qn = 0;

    __device__ u32 op_cost(u32 o) const
    {
        const u32 ga = r.op_ga[o];
        return ga == k_none ? 0 : a.rem[ga];
    }
    __device__ static u32 sat_add(u32 x, u32 y)
    {
        const u64 s = u64{x} + y;
        return s >= k_inf ? k_inf - 1 : static_cast<u32>(s);
    }
    __device__ void push(u32 p)
    {
        if (a.flags[p] & k_queued)
            return;
        a.flags[p] |= k_queued;
        a.queue[qt] = p;
        qt = qt + 1 == NP ? 0 : qt + 1;
        ++qn;
    }
    __device__ u32 pop()
    {
        const u32 p = a.queue[qh];
        qh = qh + 1 == NP ? 0 : qh + 1;
        --qn;
        a.flags[p] &= ~k_queued;
        return p;
    }
    __device__ void relax_effects(u32 o, u32 t)
    {
        for (u32 i = r.eff_begin[o]; i < r.eff_begin[o + 1]; ++i)
        {
            const u32 q = r.eff[i];
            if (t < a.cost[q])
            {
                a.cost[q] = t;
                push(q);
            }
        }
    }
    __device__ u32 pre_count(u32 o) const { return o == GO ? ng : r.pre_begin[o + 1] - r.pre_begin[o]; }
    __device__ u32 pre_at(u32 o, u32 i) const { return o == GO ? a.goal[i] : r.pre[r.pre_begin[o] + i]; }
    /// The last of the most expensive preconditions of operator o; none when one of them is unreached.
    __device__ void choose_supporter(u32 o)
    {
        u32 best = k_none, bc = 0;
        for (u32 i = 0, n = pre_count(o); i < n; ++i)
        {
            const u32 q = pre_at(o, i);
            const u32 c = a.cost[q];
            if (c == k_inf)
            {
                a.supp[o] = k_none;
                a.supp_cost[o] = k_inf;
                return;
            }
            if (best == k_none || c >= bc)
            {
                best = q;
                bc = c;
            }
        }
        a.supp[o] = best;
        a.supp_cost[o] = bc;
    }
    __device__ bool no_zero_cost_achiever(u32 p) const
    {
        if (p == G)
            return false;  // the goal operator is free
        for (u32 i = r.ach_begin[p]; i < r.ach_begin[p + 1]; ++i)
            if (op_cost(r.ach[i]) == 0)
                return false;
        return true;
    }
    /// The border and goal-zone tie-breaks of a zero-cost achiever before its supporter joins the goal zone.
    __device__ void break_supporter_ties(u32 o)
    {
        for (u32 i = 0, n = pre_count(o); i < n; ++i)
        {
            const u32 q = pre_at(o, i);
            if (a.cost[q] != a.supp_cost[o])
                continue;
            if (no_zero_cost_achiever(q) || (a.flags[q] & k_zone) == k_in_goal_zone)
            {
                a.supp[o] = q;
                return;
            }
        }
    }
    __device__ void enter_goal_zone(u32 p, u32& depth)
    {
        if (p == k_none || (a.flags[p] & k_zone) == k_in_goal_zone)
            return;
        a.flags[p] = (a.flags[p] & ~k_zone) | k_in_goal_zone;
        a.frames[2 * depth] = p;
        a.frames[2 * depth + 1] = 0;  // its next achiever
        ++depth;
    }
    /// The goal zone, depth first in the order of the recursive definition.
    __device__ void mark_goal_zone()
    {
        u32 depth = 0;
        enter_goal_zone(G, depth);
        while (depth)
        {
            const u32 p = a.frames[2 * (depth - 1)], next = a.frames[2 * (depth - 1) + 1];
            const u32 achievers = p == G ? 1 : r.ach_begin[p + 1] - r.ach_begin[p];
            if (next == achievers)
            {
                --depth;
                continue;
            }
            a.frames[2 * (depth - 1) + 1] = next + 1;
            const u32 o = p == G ? GO : r.ach[r.ach_begin[p] + next];
            if (op_cost(o) != 0 || a.supp[o] == k_none)
                continue;  // not free, or never enabled
            break_supporter_ties(o);
            enter_goal_zone(a.supp[o], depth);
        }
    }
    /// The cut: from the state's propositions along supporter edges without entering the goal zone. Returns its size.
    __device__ u32 find_cut()
    {
        u32 depth = 0, size = 0;
        for (u32 i = 0; i < ns; ++i)
        {
            const u32 p = a.state[i];
            a.flags[p] = (a.flags[p] & ~k_zone) | k_before_goal_zone;
            a.frames[depth++] = p;
        }
        while (depth)
        {
            const u32 p = a.frames[--depth];
            for (u32 j = r.pre_of_begin[p]; j < r.pre_of_begin[p + 1]; ++j)
            {
                const u32 o = r.pre_of[j];
                if (a.supp[o] != p)
                    continue;
                bool cut = false;
                for (u32 i = r.eff_begin[o]; i < r.eff_begin[o + 1] && !cut; ++i)
                    cut = (a.flags[r.eff[i]] & k_zone) == k_in_goal_zone;
                if (cut)
                {
                    a.cut[size++] = o;
                    continue;
                }
                for (u32 i = r.eff_begin[o]; i < r.eff_begin[o + 1]; ++i)
                {
                    const u32 q = r.eff[i];
                    if ((a.flags[q] & k_zone) != k_before_goal_zone)
                    {
                        a.flags[q] = (a.flags[q] & ~k_zone) | k_before_goal_zone;
                        a.frames[depth++] = q;
                    }
                }
            }
        }
        return size;
    }
};

/// LM-cut of the state `row` (words atom words) for the grounding's goal, or for the masks pos / neg (goal_words words;
/// given). Returns the value in cost units (k_inf: a dead end); status k_outside for a state or a goal outside the
/// grounding, k_invalid for a slot past r.slots.
__device__ u32 lm_cut_one(const LmCut& r, const u64* row, u32 words, const u64* pos, const u64* neg, u32 goal_words,
                          bool given, u32* base, u32 stride, u8& status)
{
    LmCutRun e{r, carve(base, stride, r), r.P + 2, r.P, r.P + 1, r.O};
    const Scratch& a = e.a;
    status = k_ok;
    for (u32 p = 0; p < e.NP; ++p)
        a.flags[p] = 0;
    // the state's propositions: init, its atoms, then the "false" propositions of the atoms that do not hold
    a.state[e.ns++] = e.init;
    bool outside = false;
    for (u32 w = 0; w < words; ++w)
        for (u64 x = row[w]; x; x &= x - 1)
        {
            const u32 slot = w * 64 + static_cast<u32>(__ffsll(static_cast<long long>(x)) - 1);
            if (slot >= r.slots)
            {
                status = k_invalid;
                return k_inf;
            }
            const u32 p = r.slot_pos[slot];
            if (p == k_none)
            {
                outside = true;
                continue;
            }
            a.state[e.ns++] = p;
            if (r.slot_neg[slot] != k_none)
                a.flags[r.slot_neg[slot]] |= k_state_false;
        }
    if (outside)
    {
        status = k_outside;
        return k_inf;
    }
    for (u32 i = 0; i < r.num_false; ++i)
        if (!(a.flags[r.false_props[i]] & k_state_false))
            a.state[e.ns++] = r.false_props[i];
    // the goal
    bool dead = false;
    if (!given)
    {
        dead = r.goal_unreachable != 0;
        for (u32 i = 0; i < r.G; ++i)
            a.goal[e.ng++] = r.goal[i];
    }
    else
    {
        // (a slot past the instance's is refused by the row's status)
        for (u32 w = 0; w < goal_words; ++w)
        {
            for (u64 x = pos[w]; x; x &= x - 1)
            {
                const u32 p = r.slot_pos[w * 64 + static_cast<u32>(__ffsll(static_cast<long long>(x)) - 1)];
                if (p == k_none)
                    dead = true;
                else
                    a.flags[p] |= k_goal_mark;
            }
            for (u64 x = neg[w]; x; x &= x - 1)
            {
                const u32 bit = static_cast<u32>(__ffsll(static_cast<long long>(x)) - 1);
                if (w >= words || !((row[w] >> bit) & 1))
                    continue;  // satisfied
                const u32 p = r.slot_neg[w * 64 + bit];
                if (p == k_none)
                    outside = true;
                else
                    a.flags[p] |= k_goal_mark;
            }
        }
        if (outside)
        {
            status = k_outside;
            return k_inf;
        }
        for (u32 p = 0; p < e.NP; ++p)
            if (a.flags[p] & k_goal_mark)
                a.goal[e.ng++] = p;  // ascending, as the CPU sorts a goal of masks
    }
    if (dead)
        return k_inf;
    for (u32 i = 0; i < e.ng; ++i)
        a.flags[a.goal[i]] |= k_in_goal;
    for (u32 ga = 0; ga < r.GA; ++ga)
        a.rem[ga] = r.ga_cost[ga];
    for (u32 w = 0; w < (r.GA + 31) / 32; ++w)
        a.marks[w] = 0;

    // h_max from the state, then the supporters on the final costs
    for (u32 p = 0; p < e.NP; ++p)
        a.cost[p] = k_inf;
    for (u32 i = 0; i < e.ns; ++i)
    {
        a.cost[a.state[i]] = 0;
        e.push(a.state[i]);
    }
    while (e.qn)
    {
        const u32 p = e.pop();
        for (u32 j = r.pre_of_begin[p]; j < r.pre_of_begin[p + 1]; ++j)
        {
            const u32 o = r.pre_of[j];
            u32 m = 0;
            for (u32 i = r.pre_begin[o]; i < r.pre_begin[o + 1] && m != k_inf; ++i)
            {
                const u32 c = a.cost[r.pre[i]];
                m = c > m ? c : m;
            }
            if (m != k_inf)
                e.relax_effects(o, LmCutRun::sat_add(m, e.op_cost(o)));
        }
    }
    for (u32 o = 0; o < r.O; ++o)
        e.choose_supporter(o);
    if (e.ng == 0)
    {
        a.supp[e.GO] = e.init;
        a.supp_cost[e.GO] = 0;
        a.cost[e.G] = 0;
    }
    else
    {
        e.choose_supporter(e.GO);
        a.cost[e.G] = a.supp_cost[e.GO];
    }
    if (a.cost[e.G] == k_inf)
        return k_inf;

    const u64 hmax = a.cost[e.G];
    u64 h = 0;
    while (a.cost[e.G] != 0)
    {
        e.mark_goal_zone();
        const u32 size = e.find_cut();
        u32 cut_cost = k_inf;
        for (u32 i = 0; i < size; ++i)
        {
            const u32 c = e.op_cost(a.cut[i]);
            cut_cost = c < cut_cost ? c : cut_cost;
        }
        if (cut_cost == 0 || cut_cost == k_inf)
        {
            status = k_outside;  // no cut is empty or free; the CPU evaluation of the state reports it
            return k_inf;
        }
        h += cut_cost;
        // every action of the cut is lowered once, then its operators propagate the new costs
        for (u32 i = 0; i < size; ++i)
        {
            const u32 ga = r.op_ga[a.cut[i]];
            const u32 bit = 1u << (ga & 31u);
            if (!(a.marks[ga >> 5] & bit))
            {
                a.marks[ga >> 5] |= bit;
                a.rem[ga] -= cut_cost;
            }
        }
        for (u32 p = 0; p < e.NP; ++p)
            a.flags[p] &= ~k_zone;
        for (u32 i = 0; i < size; ++i)
        {
            const u32 ga = r.op_ga[a.cut[i]];
            const u32 bit = 1u << (ga & 31u);
            if (!(a.marks[ga >> 5] & bit))
                continue;
            a.marks[ga >> 5] &= ~bit;
            for (u32 j = r.ga_ops_begin[ga]; j < r.ga_ops_begin[ga + 1]; ++j)
            {
                const u32 o = r.ga_ops[j];
                if (a.supp[o] != k_none)
                    e.relax_effects(o, LmCutRun::sat_add(a.supp_cost[o], e.op_cost(o)));
            }
        }
        // an operator whose supporter became cheaper takes the last of its most expensive preconditions again
        while (e.qn)
        {
            const u32 p = e.pop();
            const u32 c = a.cost[p];
            for (u32 j = r.pre_of_begin[p]; j < r.pre_of_begin[p + 1]; ++j)
            {
                const u32 o = r.pre_of[j];
                if (a.supp[o] != p || a.supp_cost[o] <= c)
                    continue;
                const u32 old = a.supp_cost[o];
                e.choose_supporter(o);
                if (a.supp_cost[o] != old)
                    e.relax_effects(o, LmCutRun::sat_add(a.supp_cost[o], e.op_cost(o)));
            }
            if ((a.flags[p] & k_in_goal) && a.supp[e.GO] == p && a.supp_cost[e.GO] > c)
            {
                e.choose_supporter(e.GO);
                a.cost[e.G] = a.supp_cost[e.GO];
            }
        }
    }
    const u64 v = h > hmax ? h : hmax;
    return v >= k_inf ? k_inf - 1 : static_cast<u32>(v);
}

/// The lane of this thread: the lanes of a slice of group_bytes, `lanes` of them, are interleaved.
__device__ __forceinline__ u32* lane_of(void* scratch, u64 group_bytes, u32 lanes)
{
    const u32 per_block = blockDim.x / lanes;
    const u64 group = u64{blockIdx.x} * per_block + threadIdx.x / lanes;
    return reinterpret_cast<u32*>(static_cast<unsigned char*>(scratch) + group * group_bytes) + threadIdx.x % lanes;
}

__global__ void k_lm_cut_states(LmCut r, Rows rows, u64 group_bytes, void* gscratch, Out out)
{
    const u32 lanes = blockDim.x < 32 ? blockDim.x : 32;
    u32* const base = lane_of(gscratch, group_bytes, lanes);
    const u64 nrows = rows.count && *rows.count < rows.n ? *rows.count : rows.n;
    const u64 threads = u64{gridDim.x} * blockDim.x;
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < nrows; i += threads)
    {
        u8 st = k_ok;
        const u32 h =
            lm_cut_one(r, rows.data + i * rows.stride, rows.words, nullptr, nullptr, 0, false, base, lanes, st);
        out.h[i] = h;
        if (out.status)
            out.status[i] = st;
        if (st == k_outside)
            atomicAdd(out.counters, 1u);
        else if (st == k_invalid)
            atomicAdd(out.counters + 1, 1u);
    }
}

bool valid(const Launch& l)
{
    return l.kind == k_lm_cut && l.blocks > 0 && l.threads > 0 && l.threads <= 1024 &&
           (l.threads % 32 == 0 || l.threads < 32) && l.group_bytes % 4 == 0 && l.scratch;
}
}  // namespace

cudaError_t launch_lm_cut(const LmCut& r, Rows rows, Launch l, Out out, cudaStream_t s)
{
    if (rows.n == 0)
        return cudaSuccess;
    if (!valid(l) || !out.h || !out.counters)
        return cudaErrorInvalidValue;
    k_lm_cut_states<<<l.blocks, l.threads, 0, s>>>(r, rows, l.group_bytes, l.scratch, out);
    return cudaGetLastError();
}

cudaError_t occupancy_lm_cut(const Launch& l, int* blocks_per_sm)
{
    *blocks_per_sm = 0;
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks_per_sm, k_lm_cut_states,
                                                         static_cast<int>(l.threads), 0);
}
}  // namespace mymyr::cuda::hk

namespace mymyr::cuda::rowh
{
namespace
{
__global__ void k_lm_cut_rows(Call c, u64 group_bytes, void* gscratch, const u32* list, const u32* count, u32* cursor)
{
    const u32 lanes = blockDim.x < 32 ? blockDim.x : 32;
    u32* const base = hk::lane_of(gscratch, group_bytes, lanes);
    for (;;)
    {
        const u32 k = atomicAdd(cursor, 1u);
        if (k >= (list ? *count : c.rows))
            break;
        const u32 i = list ? list[k] : k;
        if (!list && c.status[i])
            continue;
        const u32 id = c.task_ids ? static_cast<u32>(c.task_ids[i]) : 0u;
        const hk::LmCut r = c.lm_cut[id];
        const u64 at = c.has_goals && c.goal_rows != 1 ? i * c.goal_words : 0;
        u8 st = hk::k_ok;
        const u32 h = hk::lm_cut_one(r, c.states + u64{i} * c.stride, c.instance_words[id],
                                     c.has_goals ? c.goal_pos + at : nullptr, c.has_goals ? c.goal_neg + at : nullptr,
                                     c.has_goals ? c.goal_words : 0, c.has_goals, base, lanes, st);
        if (st != hk::k_ok)
        {
            c.value[i] = rl::row_nan();
            c.status[i] = rl::k_row_outside;
        }
        else
            c.value[i] = rl::row_value(h, c.scale[id]);
    }
}
}  // namespace

cudaError_t launch_lm_cut_rows(const Form& f, const Call& c, const u32* list, const u32* count, u32* cursor,
                               void* scratch, cudaStream_t s)
{
    if (!f.blocks || !f.threads || (f.threads >= 32 && f.threads % 32 != 0) || !scratch)
        return cudaErrorInvalidValue;
    k_lm_cut_rows<<<f.blocks, f.threads, 0, s>>>(c, f.group_bytes, scratch, list, count, cursor);
    return cudaGetLastError();
}

const void* lm_cut_rows_kernel() { return reinterpret_cast<const void*>(k_lm_cut_rows); }
}  // namespace mymyr::cuda::rowh
