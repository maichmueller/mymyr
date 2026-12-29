// The kernels of the heuristics of state rows (row_heuristic_kernels.hpp). The evaluation of a row is that of
// DeviceHeuristic (heuristic_group.cuh, h2_group.cuh), over the grounding of the row's instance. Compiled by nvcc as
// C++23; includes only the device-code subset.

#include "dynamic_shared.hpp"
#include "heuristic_group.cuh"
#include "h2_group.cuh"
#include "row_heuristic_kernels.hpp"

#include "mymyr/rl/row_status.hpp"

namespace mymyr::cuda::rowh
{
namespace
{
using hk::Relaxed;
constexpr unsigned k_begin_block = 256;
constexpr u32 k_groups_per_block = 4;  // at most: the warps of a block of 128 threads
/// Bits of a group's goal flags.
constexpr u32 k_goal_dead = 1, k_goal_outside = 2;

__global__ void k_rows_begin(Call c, u32* count, u32* list)
{
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < c.rows; i += u64{gridDim.x} * blockDim.x)
    {
        const u32 id = c.task_ids ? static_cast<u32>(c.task_ids[i]) : 0u;
        u8 status = rl::k_row_task_id;
        if (id < c.instances)
        {
            const u64 at = c.has_goals && c.goal_rows != 1 ? i * c.goal_words : 0;
            status = rl::row_status(c.states + i * c.stride, c.words, c.instance_words[id], c.slots[id],
                                    c.has_goals ? c.goal_pos + at : nullptr, c.has_goals ? c.goal_neg + at : nullptr,
                                    c.goal_words);
        }
        c.status[i] = status;
        if (status)
            c.value[i] = rl::row_nan();
        else if (list)
        {
            const u32 k = c.classes[id];
            list[u64{k} * c.rows + atomicAdd(count + k, 1u)] = static_cast<u32>(i);
        }
    }
}

/// A group's goal under given masks, written into its scratch at `list` (4 P bytes) and `flags` (P bytes, null for h²);
/// the group's copy of the record takes it. Returns false if the goal lies outside the grounding.
template<u32 KIND, class Sync>
__device__ bool given_goal(const Call& c, u64 i, u32 words, Relaxed& r, u32* list, u8* flags, u32& count, u32& bits,
                           u32 tid, u32 nt, const Sync& sync)
{
    const u64* row = c.states + i * c.stride;
    const u64 at = c.goal_rows == 1 ? 0 : i * c.goal_words;
    if (tid == 0)
    {
        count = 0;
        bits = 0;
    }
    if (flags)
        for (u32 p = tid; p < r.P; p += nt)
            flags[p] = 0;
    sync();
    auto add = [&](u32 p)
    {
        list[atomicAdd(&count, 1u)] = p;
        if (flags)
            flags[p] = 1;
    };
    // words past the instance's are zero (the row's status)
    const u32 n = c.goal_words < words ? c.goal_words : words;
    for (u32 w = tid; w < n; w += nt)
    {
        for (u64 x = c.goal_pos[at + w]; x; x &= x - 1)
        {
            const u32 slot = w * 64 + static_cast<u32>(__ffsll(static_cast<long long>(x)) - 1);
            const u32 p = r.slot_pos[slot];
            if (p == hk::k_none)
                atomicOr(&bits, k_goal_dead);
            else
                add(p);
        }
        for (u64 x = c.goal_neg[at + w]; x; x &= x - 1)
        {
            const u32 bit = static_cast<u32>(__ffsll(static_cast<long long>(x)) - 1);
            const bool holds = (row[w] >> bit) & 1;
            if (!holds && KIND != hk::k_h2)
                continue;  // satisfied at cost 0 (h² values its pairs with the "false" proposition)
            const u32 p = r.slot_neg[w * 64 + bit];
            if (p != hk::k_none)
                add(p);
            else if (holds)
                atomicOr(&bits, k_goal_outside);
        }
    }
    sync();
    if (tid == 0)
    {
        r.goal = list;
        r.G = count;
        r.is_goal = flags;
        r.goal_unreachable = bits & k_goal_dead;
    }
    sync();
    return !(bits & k_goal_outside);
}

__device__ __forceinline__ u64 align16(u64 bytes) { return (bytes + 15) & ~u64{15}; }

/// The value and status of a row from a group's result, written by the group's first thread.
__device__ __forceinline__ void write_row(const Call& c, u64 i, u32 id, u32 h, bool outside)
{
    if (outside)
    {
        c.value[i] = rl::row_nan();
        c.status[i] = rl::k_row_outside;
    }
    else
        c.value[i] = rl::row_value(h, c.scale[id]);
}

// GOALS: the rows are valued under given masks. The record of the row's instance lies in shared memory, and the kernel
// of the instances' goals has no code for masks: both keep registers low, and so the number of resident groups high.
template<u32 KIND, u32 VARIANT, bool SHARED, bool WARP, bool GOALS>
__global__ void k_row_heuristic(Call c, u64 group_bytes, void* gscratch, const u32* list, const u32* count,
                                u32* cursor)
{
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ hk::GroupState states[WARP ? k_groups_per_block : 1];
    __shared__ u32 next[WARP ? k_groups_per_block : 1];
    __shared__ u32 goal_count[WARP ? k_groups_per_block : 1];
    __shared__ u32 goal_bits[WARP ? k_groups_per_block : 1];
    const hk::Group<WARP> g;
    const u32 local = WARP ? threadIdx.x / 32 : 0;  // group within the block
    const u32 per_block = WARP ? blockDim.x / 32 : 1;
    const u64 group = u64{blockIdx.x} * per_block + local;
    unsigned char* const base = SHARED ? smem + local * group_bytes
                                       : static_cast<unsigned char*>(gscratch) + group * group_bytes;
    hk::GroupState& gs = states[local];
    __shared__ __align__(alignof(Relaxed)) unsigned char records[(WARP ? k_groups_per_block : 1) * sizeof(Relaxed)];
    Relaxed& r = reinterpret_cast<Relaxed*>(records)[local];
    hk::Arrays a{};
    u32 last = hk::k_none;
    for (;;)
    {
        if (g.tid == 0)
            next[local] = atomicAdd(cursor, 1u);
        g.sync();
        const u32 k = next[local];
        if (k >= (list ? *count : c.rows))
            break;
        const u32 i = list ? list[k] : k;
        if (!list && c.status[i])
        {
            g.sync();
            continue;
        }
        const u32 id = c.task_ids ? static_cast<u32>(c.task_ids[i]) : 0u;
        const u32 words = c.instance_words[id];
        if (id != last || GOALS)
        {
            if (g.tid == 0)
                r = c.relaxed[id];
            g.sync();
            a = hk::carve<KIND, VARIANT>(reinterpret_cast<u32*>(base), r);
            last = id;
        }
        bool outside = false;
        if constexpr (GOALS)
        {
            unsigned char* const goal = base + hk::scratch_bytes(r.P, r.O, r.GA, KIND, VARIANT, r.uniform_cost != 0);
            outside = !given_goal<KIND>(c, i, words, r, reinterpret_cast<u32*>(goal),
                                        goal + align16(u64{r.P} * sizeof(u32)), goal_count[local], goal_bits[local],
                                        g.tid, g.size, [&] { g.sync(); });
        }
        u32 h = hk::k_inf;
        if (!outside)
        {
            u8 st = hk::k_ok;
            h = hk::evaluate_one<KIND, VARIANT>(r, c.states + u64{i} * c.stride, words, a, gs, &st, g);
            outside = st != hk::k_ok;
        }
        if (g.tid == 0)
            write_row(c, i, id, h, outside);
        g.sync();
    }
}

__global__ void k_row_h2(Call c, u64 group_bytes, void* gscratch, const u32* list, const u32* count, u32* cursor)
{
    __shared__ hk::H2State st;
    __shared__ u32 next, goal_count, goal_bits;
    __shared__ __align__(alignof(Relaxed)) unsigned char record[sizeof(Relaxed)];
    Relaxed& r = *reinterpret_cast<Relaxed*>(record);
    const u32 tid = threadIdx.x;
    unsigned char* const base = static_cast<unsigned char*>(gscratch) + u64{blockIdx.x} * group_bytes;
    for (;;)
    {
        if (tid == 0)
            next = atomicAdd(cursor, 1u);
        __syncthreads();
        const u32 k = next;
        if (k >= (list ? *count : c.rows))
            break;
        const u32 i = list ? list[k] : k;
        if (!list && c.status[i])
        {
            __syncthreads();
            continue;
        }
        const u32 id = c.task_ids ? static_cast<u32>(c.task_ids[i]) : 0u;
        const u32 words = c.instance_words[id];
        if (tid == 0)
            r = c.relaxed[id];
        __syncthreads();
        bool outside = false;
        if (c.has_goals)
        {
            unsigned char* const goal = base + hk::scratch_bytes(r.P, r.O, r.GA, hk::k_h2, hk::k_sweep, false);
            outside = !given_goal<hk::k_h2>(c, i, words, r, reinterpret_cast<u32*>(goal), nullptr, goal_count,
                                            goal_bits, tid, blockDim.x, [] { __syncthreads(); });
        }
        u32 h = hk::k_inf;
        if (!outside)
        {
            u8 status = hk::k_ok;
            h = hk::h2_one(r, c.states + u64{i} * c.stride, words, base, st, &status);
            outside = status != hk::k_ok;
        }
        if (tid == 0)
            write_row(c, i, id, h, outside);
        __syncthreads();
    }
}

using Kernel = void (*)(Call, u64, void*, const u32*, const u32*, u32*);

template<u32 KIND, bool GOALS>
Kernel pick(const Form& f)
{
    if (f.variant == hk::k_sweep)
    {
        if (f.warp)
            return f.shared ? k_row_heuristic<KIND, hk::k_sweep, true, true, GOALS> : nullptr;
        return f.shared ? k_row_heuristic<KIND, hk::k_sweep, true, false, GOALS>
                        : k_row_heuristic<KIND, hk::k_sweep, false, false, GOALS>;
    }
    if (f.warp)
        return nullptr;  // a frontier takes a block
    return f.shared ? k_row_heuristic<KIND, hk::k_frontier, true, false, GOALS>
                    : k_row_heuristic<KIND, hk::k_frontier, false, false, GOALS>;
}

Kernel kernel(const Form& f)
{
    switch (f.kind)
    {
        case hk::k_max: return f.goals ? pick<hk::k_max, true>(f) : pick<hk::k_max, false>(f);
        case hk::k_add: return f.goals ? pick<hk::k_add, true>(f) : pick<hk::k_add, false>(f);
        case hk::k_ff: return f.goals ? pick<hk::k_ff, true>(f) : pick<hk::k_ff, false>(f);
        case hk::k_set_additive: return f.goals ? pick<hk::k_set_additive, true>(f) : pick<hk::k_set_additive, false>(f);
        case hk::k_h2: return f.warp || f.shared ? nullptr : k_row_h2;
        default: return nullptr;
    }
}
}  // namespace

cudaError_t launch_rows_begin(const Call& c, u32* count, u32* list, cudaStream_t s)
{
    if (c.rows == 0)
        return cudaSuccess;
    const u64 blocks = (u64{c.rows} + k_begin_block - 1) / k_begin_block;
    k_rows_begin<<<static_cast<unsigned>(blocks < 65535 ? blocks : 65535), k_begin_block, 0, s>>>(c, count, list);
    return cudaGetLastError();
}

cudaError_t launch_rows(const Form& f, const Call& c, const u32* list, const u32* count, u32* cursor, void* scratch,
                        cudaStream_t s)
{
    if (f.kind == hk::k_lm_cut)
        return launch_lm_cut_rows(f, c, list, count, cursor, scratch, s);
    const Kernel k = kernel(f);
    if (!k || !f.blocks || f.threads % 32 != 0 || (!f.shared && !scratch))
        return cudaErrorInvalidValue;
    const u64 dyn = f.shared ? f.group_bytes * (f.warp ? f.threads / 32 : 1) : 0;
    k<<<f.blocks, f.threads, dyn, s>>>(c, f.group_bytes, scratch, list, count, cursor);
    return cudaGetLastError();
}

cudaError_t occupancy(const Form& f, u64 dynamic_bytes, u64 shared_limit, int* blocks_per_multiprocessor)
{
    const void* k = f.kind == hk::k_lm_cut ? lm_cut_rows_kernel() : reinterpret_cast<const void*>(kernel(f));
    if (!k)
        return cudaErrorInvalidDeviceFunction;
    if (f.shared)
        if (const cudaError_t e = allow_dynamic_shared(k, shared_limit); e != cudaSuccess)
            return e;
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks_per_multiprocessor, k, static_cast<int>(f.threads),
                                                         dynamic_bytes);
}
}  // namespace mymyr::cuda::rowh
