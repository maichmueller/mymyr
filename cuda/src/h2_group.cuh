#pragma once
// h² of one state by one block: Jacobi sweeps over two triangular proposition-pair tables in the block's global scratch.
// The kernels that include it are those of DeviceHeuristic (h2.cu) and of the rows of many instances
// (row_heuristics.cu).
//
// Device code: included by .cu files compiled by nvcc as C++23. The definitions have internal linkage.

#include "mymyr/cuda/heuristics_kernels.hpp"

namespace mymyr::cuda::hk
{
namespace
{
/// The flags of a block, in shared memory.
struct H2State
{
    u32 flag, changed, value;
};

__device__ __forceinline__ u64 pair_index(u32 p, u32 q)
{
    const u32 x = p < q ? p : q, y = p < q ? q : p;
    return u64{y} * (y + 1) / 2 + x;
}

__device__ __forceinline__ u32 add_cost(u32 c, u32 a)
{
    return u64{c} + a >= k_inf ? k_inf - 1 : c + a;
}

__device__ bool excludes(const Relaxed& r, u32 o, u32 p)
{
    u32 b = r.excl_begin[o], e = r.excl_begin[o + 1];
    while (b < e)
    {
        const u32 mid = b + (e - b) / 2;
        if (r.excl[mid] < p)
            b = mid + 1;
        else
            e = mid;
    }
    return b < r.excl_begin[o + 1] && r.excl[b] == p;
}

/// h² of one state by the block (every thread calls it and gets the same value: k_inf for dead ends and states that are
/// not evaluated, *status their status). `scratch`: the block's scratch_bytes of global memory.
__device__ u32 h2_one(const Relaxed& r, const u64* row, u32 words, void* scratch, H2State& st, u8* status)
{
    u32& flag = st.flag;
    u32& changed = st.changed;
    u32& value = st.value;
    const u32 tid = threadIdx.x, nt = blockDim.x;
    const u64 pairs = u64{r.P} * (r.P + 1) / 2;
    auto* cost = static_cast<u32*>(scratch);
    u32* next = cost + pairs;
    u32* truth = next + pairs;
    u32* base = truth + r.P;
    if (tid == 0)
        flag = 0;
    for (u32 p = tid; p < r.P; p += nt)
        truth[p] = r.negative[p] ? 1 : 0;
    __syncthreads();
    for (u32 w = tid; w < words; w += nt)
    {
        u64 bits = row[w];
        while (bits)
        {
            const u32 slot = w * 64 + static_cast<u32>(__ffsll(static_cast<long long>(bits)) - 1);
            bits &= bits - 1;
            if (slot >= r.slots)
            {
                atomicOr(&flag, u32{k_invalid});
                continue;
            }
            const u32 p = r.slot_pos[slot];
            if (p == k_none)
            {
                atomicOr(&flag, u32{k_outside});
                continue;
            }
            truth[p] = 1;
            const u32 neg = r.slot_neg[slot];
            if (neg != k_none)
                truth[neg] = 0;
        }
    }
    __syncthreads();
    if (flag || r.goal_unreachable)
    {
        *status = flag & k_invalid ? k_invalid : flag ? k_outside : k_ok;
        return k_inf;
    }
    *status = k_ok;
    // Initially true goals have zero-cost pairs, so their answer needs no pair-table sweep.
    if (tid == 0)
        value = 0;
    __syncthreads();
    for (u32 i = tid; i < r.G; i += nt)
        if (!truth[r.goal[i]])
            atomicOr(&value, 1u);
    __syncthreads();
    if (!value)
        return 0;
    // A warp writes one triangular row so that adjacent lanes write adjacent pair costs.
    for (u32 q = tid / 32; q < r.P; q += nt / 32)
        for (u32 p = tid % 32; p <= q; p += 32)
        {
            const u64 at = pair_index(p, q);
            cost[at] = next[at] = truth[p] && truth[q] ? 0 : k_inf;
        }
    __syncthreads();
    for (;;)
    {
        if (tid == 0)
            changed = 0;
        for (u32 o = tid; o < r.O; o += nt)
        {
            u32 c = 0;
            for (u32 i = r.pre_begin[o]; i < r.pre_begin[o + 1] && c != k_inf; ++i)
                for (u32 j = i; j < r.pre_begin[o + 1] && c != k_inf; ++j)
                {
                    const u32 v = cost[pair_index(r.pre[i], r.pre[j])];
                    c = v > c ? v : c;
                }
            base[o] = c;
        }
        __syncthreads();
        for (u32 o = tid; o < r.O; o += nt)
        {
            if (base[o] == k_inf)
                continue;
            const u32 v = add_cost(base[o], r.opcost[o]);
            for (u32 i = r.eff_begin[o]; i < r.eff_begin[o + 1]; ++i)
                for (u32 j = i; j < r.eff_begin[o + 1]; ++j)
                {
                    const u32 p = r.eff[i], q = r.eff[j];
                    if (r.complement[p] != q && v < cost[pair_index(p, q)])
                        atomicMin(next + pair_index(p, q), v);
                }
            if (!r.axiom[o])
            {
                const u32 ga = r.op_ga[o];
                for (u32 j = r.ga_ops_begin[ga]; j < r.ga_ops_begin[ga + 1]; ++j)
                {
                    const u32 other = r.ga_ops[j];
                    if (other == o || base[other] == k_inf)
                        continue;
                    const u32 c = base[o] > base[other] ? base[o] : base[other];
                    const u32 both = add_cost(c, r.opcost[o]);
                    for (u32 i = r.eff_begin[o]; i < r.eff_begin[o + 1]; ++i)
                        for (u32 k = r.eff_begin[other]; k < r.eff_begin[other + 1]; ++k)
                        {
                            const u32 p = r.eff[i], q = r.eff[k];
                            if (p != q && r.complement[p] != q && both < cost[pair_index(p, q)])
                                atomicMin(next + pair_index(p, q), both);
                        }
                }
            }
        }
        __syncthreads();
        // A lane owns each pair's persistence minimum. Achiever lists avoid scanning operators that cannot
        // change either endpoint, and the single writer avoids contention between their persistence updates.
        for (u32 q = tid / 32; q < r.P; q += nt / 32)
            for (u32 p = tid % 32; p < q; p += 32)
            {
                if (r.complement[p] == q)
                    continue;
                const u64 at = pair_index(p, q);
                u32 best = next[at];
                for (u32 side = 0; side < 2; ++side)
                {
                    const u32 effect = side ? q : p, keep = side ? p : q;
                    for (u32 i = r.ach_begin[effect]; i < r.ach_begin[effect + 1]; ++i)
                    {
                        const u32 o = r.ach[i];
                        u32 c = base[o];
                        if (c == k_inf || add_cost(c, r.opcost[o]) >= best || excludes(r, o, keep))
                            continue;
                        if (r.pre_begin[o] == r.pre_begin[o + 1])
                            c = cost[pair_index(keep, keep)];
                        else
                            for (u32 j = r.pre_begin[o]; j < r.pre_begin[o + 1] && c != k_inf; ++j)
                            {
                                const u32 v = cost[pair_index(r.pre[j], keep)];
                                c = v > c ? v : c;
                            }
                        if (c != k_inf)
                        {
                            const u32 v = add_cost(c, r.opcost[o]);
                            best = v < best ? v : best;
                        }
                    }
                }
                next[at] = best;
            }
        __syncthreads();
        for (u64 i = tid; i < pairs; i += nt)
        {
            if (next[i] < cost[i])
                atomicOr(&changed, 1u);
            cost[i] = next[i];
        }
        __syncthreads();
        const bool done = changed == 0;
        __syncthreads();  // Every warp reads the flag before thread 0 clears it for another sweep.
        if (done)
            break;
    }
    if (tid == 0)
        value = 0;
    __syncthreads();
    for (u32 i = tid; i < r.G; i += nt)
        for (u32 j = i; j < r.G; ++j)
            atomicMax(&value, cost[pair_index(r.goal[i], r.goal[j])]);
    __syncthreads();
    return value;
}
}  // namespace
}  // namespace mymyr::cuda::hk
