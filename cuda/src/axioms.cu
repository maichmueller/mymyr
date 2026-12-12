// Axiom strata on the device (include/mymyr/cuda/lifted.hpp, launch_axioms): the CPU's AxiomEvaluator
// (src/mymyr/axioms/evaluator.cpp) per parent, over section "plan" of the device task, with the matcher executors of the
// successor kernels (lifted_device.cuh). Also the goal test over derived bitsets and a row gather.
// Compiled by nvcc as C++23; includes only the device-code subset.

#include "lifted_device.cuh"
#include "mymyr/encoding/buffers.hpp"

namespace mymyr::cuda::lifted
{
namespace
{
constexpr unsigned k_axiom_block = 128;
constexpr u64 k_encoding_axioms_blocks = 512;  // the blocks an encoding evaluation aims for

/// The body of axiom k over one parent: `emit` gets each binding of its body (Split: the part split_i of split_n, see
/// run_fixed), with the device's matcher (rl::dev::device_fc: derived atoms are a set, the order never matters).
template<u32 OW, bool FC, bool Split = false, class Emit>
__device__ __forceinline__ void run_body(const TaskView& t, u32 k, const StateRef& s, const u64* view, u32* bind, Emit&& emit,
                                         u32 split_n = 1, u32 split_i = 0)
{
    const u32* mx = t.matcher + u64{t.axiom[u64{k} * 2 + 1]} * k_mc_count;
    if constexpr (FC)
    {
        if (device_fc(mx[k_mc_flags], MatchOrder::Free))
        {
            run_fc<OW, Split>(t, mx, s, view, bind, emit, split_n, split_i);
            return;
        }
    }
    run_fixed<OW, k_max_depth, Split>(t, mx, s, view, bind, emit, split_n, split_i);
}

/// The slot of the head of axiom k under binding b, or k_none (reported as missing under lazy slots).
__device__ __forceinline__ u32 head_slot(const TaskView& t, u32 k, const u32* b, const Derived& d)
{
    const u64 key = pattern_key(t, t.axiom[u64{k} * 2], b);
    const u32 slot = slot_of(t, key);
    if (slot == k_none)
    {
        if (d.missing_bits && key < t.atom_total)
            atomicOr(d.missing_bits + (key >> 5), 1u << (key & 31));
        if (d.missing_flag)
            *d.missing_flag = 1;
        return k_none;
    }
    return (slot >> 6) < d.words ? slot : k_none;  // (slot_of covers only this upload's derived slots)
}

/// One lane per parent through strata [s_begin, s_end), as the CPU's AxiomEvaluator does. A new derived atom is set in
/// the bitset and pushed into the parent's view at once (Engine::add_derived), so the axioms after it in the same round
/// see it.
template<u32 OW, bool FC>
__device__ __forceinline__ void close_axioms(const TaskView& t, Parents p, Views v, Derived d, u32 s_begin, u32 s_end, u64 i)
{
    u64* der = d.data + i * d.words;
    u64* view = v.data + i * v.words;
    const StateRef s{p.data + i * p.stride, p.words, der, d.words};
    u32 bind[k_max_depth];
    for (u32 si = s_begin; si < s_end; ++si)
    {
        const u32* st = t.stratum + u64{si} * 3;
        const u32 begin = st[0], end = st[0] + st[1];
        const bool recursive = st[2] != 0;
        u64 prev = ~u64{0}, cur = 0;
        bool first = true;
        for (;;)
        {
            cur = 0;
            for (u32 k = begin; k < end; ++k)
            {
                const u64 reads = d.reads ? d.reads[u64{k} * 2] : ~u64{0};
                if (!first && (reads & (prev | cur)) == 0)
                    continue;  // nothing it reads changed since its last run
                const u64 head_bit = d.reads ? d.reads[u64{k} * 2 + 1] : ~u64{0};
                auto emit = [&](const u32* b)
                {
                    const u32 slot = head_slot(t, k, b, d);
                    if (slot == k_none)
                        return;
                    const u64 bit = u64{1} << (slot & 63);
                    if (der[slot >> 6] & bit)
                        return;
                    der[slot >> 6] |= bit;
                    const u32* op = t.derived_view_op + u64{slot} * 4;
                    if (op[0] != k_none)
                        view[u64{op[0]} * OW + (op[1] >> 6)] |= u64{1} << (op[1] & 63);
                    if (op[2] != k_none)
                        view[u64{op[2]} * OW + (op[3] >> 6)] |= u64{1} << (op[3] & 63);
                    cur |= head_bit;
                };
                run_body<OW, FC>(t, k, s, view, bind, emit);
            }
            first = false;
            prev = cur;
            if (!recursive || cur == 0)
                break;
        }
    }
}

template<u32 OW, bool FC>
__global__ void __launch_bounds__(k_axiom_block) k_axioms(TaskView t, Parents p, Views v, Derived d, u32 s_begin, u32 s_end)
{
    const u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i < live_rows(p))
        close_axioms<OW, FC>(t, p, v, d, s_begin, s_end, i);
}

/// The rows of the batch close their derived atoms: the rows whose instance has object-bitset width OW and reads derived
/// atoms under the call's goal mode, each with its instance's task (instances[task id]), forward checking and
/// semi-naive skipping. A block takes `per_block` rows (a power of two up to 32), each row k_axiom_block / per_block
/// workers: they clear and fill its view together, split the bodies of a flat stratum (one whose bodies read none of
/// its heads, as launch_axioms runs them; its words are set atomically) and leave the rounds of the other strata to
/// the row's first worker. Rows of other instances keep their derived words and views untouched. `first`: the launch
/// also flags the rows of instances the device cannot evaluate.
template<u32 OW, bool FC>
__global__ void __launch_bounds__(k_axiom_block)
    k_encoding_axioms(const EncodingAxiomInstance* instances, u32 count, Parents p, Views v, Derived d, u64 rows,
                      const i32* ids, u32 mode, bool first, u32* invalid, const i64* live, const u64* start, u64 capacity,
                      u32 per_block)
{
    __shared__ u32 block_strata;
    if (live)
        rows = encoding::live_graphs(*live, rows);
    const u64 offset = start ? *start % capacity : 0;
    const u32 workers = k_axiom_block / per_block;
    const u32 lane = threadIdx.x % per_block, worker = threadIdx.x / per_block;
    auto set = [](u64* w, u64 bit) { atomicOr(reinterpret_cast<unsigned long long*>(w), static_cast<unsigned long long>(bit)); };
    // the loop bound is the same for every thread of the block, so the barriers inside are reached by all of them
    for (u64 base = u64{blockIdx.x} * per_block; base < rows; base += u64{gridDim.x} * per_block)
    {
        const u64 i = base + lane;
        u64 source = i;
        if (start)
        {
            source = offset + i;
            if (source >= capacity)
                source -= capacity;
        }
        const EncodingAxiomInstance* instance = nullptr;
        if (i < rows)
        {
            const i32 id = ids ? ids[source] : 0;
            if (id >= 0 && static_cast<u32>(id) < count)  // (else the encoder flags the row)
            {
                instance = instances + id;
                if (!((instance->modes >> mode) & 1u))
                    instance = nullptr;
                else if (instance->refused)
                {
                    if (first && worker == 0)
                        atomicOr(invalid, 1u);
                    instance = nullptr;
                }
                else if (instance->view.ow != OW)
                    instance = nullptr;
            }
        }
        const TaskView* t = instance ? &instance->view : nullptr;
        u64* der = d.data + i * d.words;
        u64* view = v.data + i * v.words;
        const u64* state = p.data + source * p.stride;
        // rows narrower than their instance keep zero derived words
        const bool evaluate = t && p.words >= (u64{t->fluent_slots} + 63) / 64;
        if (t)
            for (u32 w = worker; w < d.words; w += workers)
                der[w] = 0;
        if (evaluate)
            for (u64 w = worker, n = u64{t->view_rows} * OW; w < n; w += workers)
                view[w] = 0;
        if (threadIdx.x == 0)
            block_strata = 0;
        __syncthreads();
        if (evaluate)
        {
            for (u32 slot = worker; slot < t->fluent_slots; slot += workers)
                if ((state[slot >> 6] >> (slot & 63)) & 1)
                {
                    const u32* op = t->fluent_view_op + u64{slot} * 4;
                    if (op[0] != k_none)
                        set(view + u64{op[0]} * OW + (op[1] >> 6), u64{1} << (op[1] & 63));
                    if (op[2] != k_none)
                        set(view + u64{op[2]} * OW + (op[3] >> 6), u64{1} << (op[3] & 63));
                }
            if (worker == 0)
                atomicMax(&block_strata, t->n_strata);
        }
        __syncthreads();
        const u32 strata = block_strata;
        Parents row = p;
        row.data = state;
        Derived row_derived = d;
        row_derived.data = der;
        row_derived.reads = instance ? instance->reads : nullptr;
        const StateRef s{state, p.words, der, d.words};
        u32 bind[k_max_depth];
        for (u32 si = 0; si < strata; ++si)
        {
            if (evaluate && si < t->n_strata)
            {
                const u32* st = t->stratum + u64{si} * 3;
                const u32 begin = st[0], axioms = st[1];
                bool flat = row_derived.reads != nullptr;
                for (u32 k = begin; flat && k < begin + axioms; ++k)
                    flat = row_derived.reads[u64{k} * 2] == 0;
                if (flat)
                {
                    const u32 split = axioms < workers ? workers / axioms : 1;
                    for (u32 j = worker; j < axioms * split; j += workers)
                    {
                        const u32 k = begin + j / split;
                        auto emit = [&](const u32* b)
                        {
                            const u32 slot = head_slot(*t, k, b, d);
                            if (slot == k_none)
                                return;
                            const u64 bit = u64{1} << (slot & 63);
                            if (der[slot >> 6] & bit)
                                return;
                            set(der + (slot >> 6), bit);
                            const u32* op = t->derived_view_op + u64{slot} * 4;
                            if (op[0] != k_none)
                                set(view + u64{op[0]} * OW + (op[1] >> 6), u64{1} << (op[1] & 63));
                            if (op[2] != k_none)
                                set(view + u64{op[2]} * OW + (op[3] >> 6), u64{1} << (op[3] & 63));
                        };
                        run_body<OW, FC, true>(*t, k, s, view, bind, emit, split, j % split);
                    }
                }
                else if (worker == 0)
                    close_axioms<OW, FC>(*t, row, Views{view, v.words}, row_derived, si, si + 1, 0);
            }
            __syncthreads();
        }
        __syncthreads();  // block_strata is reset by the next rows
    }
}

/// A flat stratum (lifted::Strata): axioms [a_begin, a_end), each body searched by `split` lanes per parent (run_fixed's
/// Split). A block takes 32 parents, its warps the (axiom, part) jobs in turn. The stratum's bodies read none of its
/// heads, so the lanes of one parent only share the words they set, atomically, and a binding found twice sets nothing
/// new.
template<u32 OW, bool FC>
__global__ void __launch_bounds__(k_axiom_block)
    k_axioms_flat(TaskView t, Parents p, Views v, Derived d, u32 a_begin, u32 a_end, u32 split)
{
    const u64 i = u64{blockIdx.x} * 32 + (threadIdx.x & 31);
    if (i >= live_rows(p))
        return;
    const u32 warp = threadIdx.x >> 5, warps = blockDim.x >> 5;
    u64* der = d.data + i * d.words;
    u64* view = v.data + i * v.words;
    const StateRef s{p.data + i * p.stride, p.words, der, d.words};
    u32 bind[k_max_depth];
    auto set = [](u64* w, u64 bit) { atomicOr(reinterpret_cast<unsigned long long*>(w), static_cast<unsigned long long>(bit)); };
    const u32 jobs = (a_end - a_begin) * split;
    for (u32 j = warp; j < jobs; j += warps)
    {
        const u32 k = a_begin + j / split;
        auto emit = [&](const u32* b)
        {
            const u32 slot = head_slot(t, k, b, d);
            if (slot == k_none)
                return;
            const u64 bit = u64{1} << (slot & 63);
            if (der[slot >> 6] & bit)
                return;
            set(der + (slot >> 6), bit);
            const u32* op = t.derived_view_op + u64{slot} * 4;
            if (op[0] != k_none)
                set(view + u64{op[0]} * OW + (op[1] >> 6), u64{1} << (op[1] & 63));
            if (op[2] != k_none)
                set(view + u64{op[2]} * OW + (op[3] >> 6), u64{1} << (op[3] & 63));
        };
        run_body<OW, FC, true>(t, k, s, view, bind, emit, split, j % split);
    }
}

template<u32 OW, bool FC>
cudaError_t launch_axioms_ow(const TaskView& t, Parents p, Views v, Derived d, const Strata& st, cudaStream_t s)
{
    const u64 seq_blocks = (u64{p.rows} + k_axiom_block - 1) / k_axiom_block;
    const u64 flat_blocks = (u64{p.rows} + 31) / 32;
    if (flat_blocks > 0x7FFFFFFFull)
        return cudaErrorInvalidValue;
    for (u32 a = 0; a < st.n;)
    {
        if (st.flat[a])
        {
            if (st.count[a])
            {
                // strata of fewer axioms than a block has warps: the lanes split each body's search
                constexpr u32 warps = k_axiom_block / 32;
                const u32 split = st.count[a] < warps ? warps / st.count[a] : 1;
                const u32 jobs = st.count[a] * split;
                const u32 threads = 32 * (jobs < warps ? jobs : warps);
                k_axioms_flat<OW, FC><<<static_cast<unsigned>(flat_blocks), threads, 0, s>>>(t, p, v, d, st.begin[a],
                                                                                           st.begin[a] + st.count[a], split);
                if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
                    return e;
            }
            ++a;
            continue;
        }
        u32 b = a + 1;
        while (b < st.n && !st.flat[b])
            ++b;
        k_axioms<OW, FC><<<static_cast<unsigned>(seq_blocks), k_axiom_block, 0, s>>>(t, p, v, d, a, b);
        if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
            return e;
        a = b;
    }
    return cudaSuccess;
}

template<u32 OW>
cudaError_t launch_encoding_axioms_ow(const EncodingAxioms& a, bool fc, bool first, cudaStream_t stream)
{
    Parents p;
    p.data = a.states;
    p.stride = a.stride;
    p.words = a.words;
    const Views v{a.views, a.view_words};
    Derived d;
    d.data = a.derived;
    d.words = a.derived_words;
    // rows per block: 32 once there are enough rows for k_encoding_axioms_blocks blocks, fewer (more workers per row)
    // below
    u32 per_block = 1;
    while (per_block < 32 && a.rows >= u64{per_block} * 2 * k_encoding_axioms_blocks)
        per_block *= 2;
    const u64 wanted = (a.rows + per_block - 1) / per_block;
    const unsigned blocks = static_cast<unsigned>(wanted < 65535 ? wanted : 65535);
    if constexpr (OW <= k_max_fc_ow)
        if (fc)
        {
            k_encoding_axioms<OW, true><<<blocks, k_axiom_block, 0, stream>>>(a.instances, a.count, p, v, d, a.rows,
                a.task_ids, a.mode, first, a.invalid, a.live, a.row_start, a.row_capacity, per_block);
            return cudaGetLastError();
        }
    k_encoding_axioms<OW, false><<<blocks, k_axiom_block, 0, stream>>>(a.instances, a.count, p, v, d, a.rows,
        a.task_ids, a.mode, first, a.invalid, a.live, a.row_start, a.row_capacity, per_block);
    return cudaGetLastError();
}

__global__ void k_goal_rows_derived(TaskView t, const u64* states, u32 words, u64 n, const u64* derived, u32 dw, u8* out)
{
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < n; i += u64{gridDim.x} * blockDim.x)
        out[i] = goal_holds(t, states + i * words, words, derived ? derived + i * dw : nullptr, dw) ? 1 : 0;
}

__global__ void k_gather_rows(const u64* src, u64 stride, u32 words, u64 src_rows, const u32* order, u64 n, u64* dst)
{
    const u64 total = n * words;
    for (u64 at = u64{blockIdx.x} * blockDim.x + threadIdx.x; at < total; at += u64{gridDim.x} * blockDim.x)
    {
        const u64 i = at / words;
        const u32 w = static_cast<u32>(at % words);
        const u64 r = order ? order[i] : i;
        dst[at] = r >= src_rows ? 0 : src[r * stride + w];
    }
}
}  // namespace

cudaError_t launch_axioms(const rl::dev::TaskView& t, Parents p, Views v, Derived d, bool fc, const Strata& st,
                          cudaStream_t s)
{
    if (p.rows == 0 || t.n_strata == 0)
        return cudaSuccess;
    if (d.words == 0 || !d.data || st.n != t.n_strata || !st.begin || !st.count || !st.flat)
        return cudaErrorInvalidValue;
    if (const cudaError_t e = cudaMemsetAsync(d.data, 0, u64{p.rows} * d.words * sizeof(u64), s); e != cudaSuccess)
        return e;
    if (fc)
    {
        switch (t.ow)
        {
            case 1: return launch_axioms_ow<1, true>(t, p, v, d, st, s);
            case 2: return launch_axioms_ow<2, true>(t, p, v, d, st, s);
            case 3: return launch_axioms_ow<3, true>(t, p, v, d, st, s);
            case 4: return launch_axioms_ow<4, true>(t, p, v, d, st, s);
            default: return cudaErrorInvalidValue;
        }
    }
    switch (t.ow)
    {
        case 1: return launch_axioms_ow<1, false>(t, p, v, d, st, s);
        case 2: return launch_axioms_ow<2, false>(t, p, v, d, st, s);
        case 3: return launch_axioms_ow<3, false>(t, p, v, d, st, s);
        case 4: return launch_axioms_ow<4, false>(t, p, v, d, st, s);
        case 5: return launch_axioms_ow<5, false>(t, p, v, d, st, s);
        case 6: return launch_axioms_ow<6, false>(t, p, v, d, st, s);
        case 7: return launch_axioms_ow<7, false>(t, p, v, d, st, s);
        case 8: return launch_axioms_ow<8, false>(t, p, v, d, st, s);
        case 12: return launch_axioms_ow<12, false>(t, p, v, d, st, s);
        case 16: return launch_axioms_ow<16, false>(t, p, v, d, st, s);
        case 24: return launch_axioms_ow<24, false>(t, p, v, d, st, s);
        case 32: return launch_axioms_ow<32, false>(t, p, v, d, st, s);
        default: return cudaErrorInvalidValue;
    }
}

cudaError_t launch_encoding_axioms(const EncodingAxioms& a, cudaStream_t stream)
{
    if (!a.rows || !a.launches)
        return cudaSuccess;
    if (!a.instances || !a.derived || !a.views || !a.invalid || !a.class_ow || (a.row_start && !a.row_capacity))
        return cudaErrorInvalidValue;
    for (u32 k = 0; k < a.launches; ++k)
    {
        const bool fc = a.class_fc && a.class_fc[k];
        cudaError_t e = cudaErrorInvalidValue;
        switch (a.class_ow[k])
        {
            case 1: e = launch_encoding_axioms_ow<1>(a, fc, k == 0, stream); break;
            case 2: e = launch_encoding_axioms_ow<2>(a, fc, k == 0, stream); break;
            case 3: e = launch_encoding_axioms_ow<3>(a, fc, k == 0, stream); break;
            case 4: e = launch_encoding_axioms_ow<4>(a, fc, k == 0, stream); break;
            case 5: e = launch_encoding_axioms_ow<5>(a, fc, k == 0, stream); break;
            case 6: e = launch_encoding_axioms_ow<6>(a, fc, k == 0, stream); break;
            case 7: e = launch_encoding_axioms_ow<7>(a, fc, k == 0, stream); break;
            case 8: e = launch_encoding_axioms_ow<8>(a, fc, k == 0, stream); break;
            case 12: e = launch_encoding_axioms_ow<12>(a, fc, k == 0, stream); break;
            case 16: e = launch_encoding_axioms_ow<16>(a, fc, k == 0, stream); break;
            case 24: e = launch_encoding_axioms_ow<24>(a, fc, k == 0, stream); break;
            case 32: e = launch_encoding_axioms_ow<32>(a, fc, k == 0, stream); break;
            default: break;
        }
        if (e != cudaSuccess)
            return e;
    }
    return cudaSuccess;
}

cudaError_t launch_goal_rows_derived(const rl::dev::TaskView& t, const u64* states, u32 words, u64 n, const u64* derived,
                                     u32 derived_words, u8* out, cudaStream_t s)
{
    if (n)
        k_goal_rows_derived<<<grid_for(n), k_block, 0, s>>>(t, states, words, n, derived, derived_words, out);
    return cudaGetLastError();
}

cudaError_t launch_gather_rows(const u64* src, u64 stride, u32 words, u64 src_rows, const u32* order, u64 n, u64* dst,
                               cudaStream_t s)
{
    if (n && words)
        k_gather_rows<<<grid_for(n * words), k_block, 0, s>>>(src, stride, words, src_rows, order, n, dst);
    return cudaGetLastError();
}
}  // namespace mymyr::cuda::lifted
