// The batched grounded heuristics (include/mymyr/cuda/heuristics_kernels.hpp): one group of threads (a block or a
// warp) per state (heuristic_group.cuh); the costs by Jacobi sweeps of the relaxed Bellman-Ford update or by the bucketed frontier (a
// generalized Dijkstra: precondition counters, the cheapest unsettled propositions settled per round), then h_FF's
// supporter levels (none for uniform costs: the smallest tight achievers) and the relaxed plan. Compiled by nvcc as
// C++23; includes only the device-code subset.

#include "dynamic_shared.hpp"
#include "heuristic_group.cuh"

namespace mymyr::cuda::hk
{
namespace
{
template<u32 KIND, u32 VARIANT, bool SHARED, bool WARP>
__global__ void k_evaluate(Relaxed r, Rows rows, u64 group_bytes, void* gscratch, Out out)
{
    extern __shared__ __align__(16) unsigned char smem[];
    __shared__ GroupState states[WARP ? k_max_groups_per_block : 1];
    const Group<WARP> g;
    const u32 local = WARP ? threadIdx.x / 32 : 0;             // group within the block
    const u32 per_block = WARP ? blockDim.x / 32 : 1;
    const u64 group = u64{blockIdx.x} * per_block + local;       // global group index
    const u64 groups = u64{gridDim.x} * per_block;
    u32* base = SHARED ? reinterpret_cast<u32*>(smem + local * group_bytes)
                       : reinterpret_cast<u32*>(static_cast<unsigned char*>(gscratch) + group * group_bytes);
    const Arrays a = carve<KIND, VARIANT>(base, r);
    GroupState& gs = states[local];
    const u64 nrows = rows.count && *rows.count < rows.n ? *rows.count : rows.n;
    constexpr bool k_plans = KIND == k_ff || KIND == k_set_additive;
    const u32 plan_words = k_plans && out.plans ? out.plan_words : 0;
    for (u64 i = group; i < nrows; i += groups)
    {
        u8 st = k_ok;
        const u32 h = evaluate_one<KIND, VARIANT>(r, rows.data + i * rows.stride, rows.words, a, gs, &st, g);
        if constexpr (k_plans)
        {
            // (a state with a finite value has walked its relaxed plan; the others have none)
            for (u32 w = g.tid; w < plan_words; w += g.size)
                out.plans[i * plan_words + w] = h != k_inf && st == k_ok ? a.gbits[w] : 0u;
        }
        if (g.tid == 0)
        {
            out.h[i] = h;
            if (out.status)
                out.status[i] = st;
            if (st == k_outside)
                atomicAdd(out.counters, 1u);
            else if (st == k_invalid)
                atomicAdd(out.counters + 1, 1u);
        }
        g.sync();
    }
}

__global__ void k_to_f64(const u32* h, u64 n, f64 scale, f64* out)
{
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < n; i += u64{gridDim.x} * blockDim.x)
        out[i] = h[i] == k_inf ? __longlong_as_double(0x7FF0000000000000ll) : static_cast<f64>(h[i]) / scale;
}

using Kernel = void (*)(Relaxed, Rows, u64, void*, Out);

template<u32 KIND, u32 VARIANT>
Kernel pick(bool shared, bool warp)
{
    if (shared)
        return warp ? k_evaluate<KIND, VARIANT, true, true> : k_evaluate<KIND, VARIANT, true, false>;
    return warp ? k_evaluate<KIND, VARIANT, false, true> : k_evaluate<KIND, VARIANT, false, false>;
}

Kernel kernel_of(const Launch& l)
{
    const bool sh = l.shared != 0, wp = l.warp != 0;
    switch (l.kind * 2 + l.variant)
    {
        case k_max * 2 + k_sweep: return pick<k_max, k_sweep>(sh, wp);
        case k_max * 2 + k_frontier: return pick<k_max, k_frontier>(sh, wp);
        case k_add * 2 + k_sweep: return pick<k_add, k_sweep>(sh, wp);
        case k_add * 2 + k_frontier: return pick<k_add, k_frontier>(sh, wp);
        case k_ff * 2 + k_sweep: return pick<k_ff, k_sweep>(sh, wp);
        case k_ff * 2 + k_frontier: return pick<k_ff, k_frontier>(sh, wp);
        case k_set_additive * 2 + k_sweep: return pick<k_set_additive, k_sweep>(sh, wp);
        case k_set_additive * 2 + k_frontier: return pick<k_set_additive, k_frontier>(sh, wp);
        default: return nullptr;
    }
}

u64 dynamic_bytes(const Launch& l)
{
    if (!l.shared)
        return 0;
    return l.group_bytes * (l.warp ? l.threads / 32 : 1);
}

bool valid(const Launch& l)
{
    return l.variant <= k_frontier && l.kind <= k_set_additive && l.threads >= 32 && l.threads % 32 == 0 && l.threads <= 1024 &&
           l.blocks > 0 && l.group_bytes % 16 == 0 && (l.shared || l.scratch) && (!l.warp || l.threads / 32 <= k_max_groups_per_block);
}
}  // namespace

cudaError_t launch_evaluate(const Relaxed& r, Rows rows, Launch l, Out out, cudaStream_t s)
{
    if (rows.n == 0)
        return cudaSuccess;
    if (l.kind == k_h2)
        return launch_h2(r, rows, l, out, s);
    const Kernel k = kernel_of(l);
    if (!k || !valid(l) || !out.h || !out.counters)
        return cudaErrorInvalidValue;
    const u64 dyn = dynamic_bytes(l);
    if (dyn > 0)
        if (const cudaError_t e = allow_dynamic_shared(reinterpret_cast<const void*>(k), dyn); e != cudaSuccess)
            return e;
    k<<<l.blocks, l.threads, dyn, s>>>(r, rows, l.group_bytes, l.scratch, out);
    return cudaGetLastError();
}

cudaError_t launch_to_f64(const u32* h, u64 n, f64 scale, f64* out, cudaStream_t s)
{
    if (n == 0)
        return cudaSuccess;
    const u64 g = (n + 255) / 256;
    k_to_f64<<<static_cast<unsigned>(g < 65535 ? g : 65535), 256, 0, s>>>(h, n, scale, out);
    return cudaGetLastError();
}

cudaError_t occupancy(const Launch& l, int* blocks_per_sm)
{
    *blocks_per_sm = 0;
    if (l.kind == k_h2)
        return occupancy_h2(l, blocks_per_sm);
    const Kernel k = kernel_of(l);
    Launch v = l;
    v.blocks = 1;
    if (!v.shared)
        v.scratch = reinterpret_cast<void*>(16);  // not dereferenced
    if (!k || !valid(v))
        return cudaErrorInvalidValue;
    const u64 dyn = dynamic_bytes(l);
    if (dyn > 0)
        if (const cudaError_t e = allow_dynamic_shared(reinterpret_cast<const void*>(k), dyn); e != cudaSuccess)
            return e;
    return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks_per_sm, k, static_cast<int>(l.threads), dyn);
}
}  // namespace mymyr::cuda::hk
