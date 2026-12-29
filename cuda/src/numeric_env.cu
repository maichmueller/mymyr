// The moves of the environment steps over numeric tables (include/mymyr/cuda/numeric_kernels.hpp): by index (Pick),
// the successor of a picked (schema, rank), found by searching the row's bindings of the schema again; by label
// (LabelNumeric), the successor of the given binding. Compiled with --fmad=false, as numeric.cu.

#include "numeric_writer.cuh"

namespace mymyr::cuda::numeric
{
namespace
{
constexpr u32 pick_block = 128;
/// When the successors are numbered in the sorted order: the keys a pass over the bindings keeps; the windows of as
/// many keys that a schema's successors may take for the passes to go through them in order (with more, passes count the
/// bindings by their keys first); and the key bits by whose value such a pass counts (as many u32 counts as the keys'
/// memory holds).
constexpr u32 k_pick_keys = 32, k_pick_windows = 6, k_pick_digit = 6;
static_assert((u32{1} << k_pick_digit) * sizeof(u32) == k_pick_keys * sizeof(u64));

/// The cost of the move by `schema` and `binding` from the device row `before` to the writer's values, of instance k:
/// of a schema whose cost depends on the state (dynamic), as heuristics::ActionCosts::step_cost over the step's writes:
/// the sum of the increases of total-cost, the change of the metric, or 1; else by the instance's program.
template<u32 OW>
__device__ __forceinline__ f32 numeric_move_cost(const ActionWriter<OW>& writer, const TaskView& t, u32 k, u32 schema,
                                                 const u32* binding, const u64* before_values, bool dynamic,
                                                 const Metric* metrics, const costs::Program* programs)
{
    if (!dynamic)
        return costs::step_at(programs, nullptr, nullptr, k, schema, binding);
    const Metric metric = metrics[k];
    f64 value = 1;
    if (metric.kind == 1)
        value = writer.aux_value;
    else if (metric.kind == 2)
    {
        const f64 before = numeric_eval(t.numeric, metric.begin, metric.end, before_values, nullptr, t.num_objects);
        const f64 after = numeric_eval(t.numeric, metric.begin, metric.end, writer.values, nullptr, t.num_objects);
        value = 0.0 + (after - before);
    }
    return static_cast<f32>(value);
}

/// The row y in the CPU encoding ([words atom words | numeric words], row_words together) of the device row d
/// [nw atom words | one double per slot].
__device__ __forceinline__ void cpu_row(const TaskView& t, const u64* d, u32 nw, u64* y, u32 words, u32 row_words)
{
    for (u32 w = 0; w < nw; ++w)
        y[w] = d[w];
    for (u32 w = nw; w < row_words; ++w)
        y[w] = 0;
    for (u32 slot = 0; slot < t.numeric.slots; ++slot)
        if (t.numeric.storage)
            y[words + (slot >> 1)] |= u64{static_cast<u32>(static_cast<i32>(numeric_value(d + nw, slot)))}
                                      << ((slot & 1) * 32);
        else
            y[words + slot] = d[nw + slot];
}

/// One thread per (launch position), over the rows of m.ow.
template<u32 OW>
__global__ void pick_multi(Pick a)
{
    const u64 at = u64{blockIdx.x} * blockDim.x + threadIdx.x;
    u32 li, k;
    if (at >= a.parents.rows || !multi_row<OW>(a.m, at, li, k))
        return;
    const u32 schema = a.schema[li];
    if (schema == k_none)
        return;
    const TaskView& t = a.m.views[k];
    const Parents& p = a.parents;
    const u64* row = p.data + u64{li} * p.stride;
    const u64* derived = p.derived ? p.derived + u64{li} * p.derived_words : nullptr;
    const u32 kind = a.m.fc_of[u64{k} * a.m.num_schemas + schema];
    const u32 rank = a.rank[li];
    u32 chosen[k_max_depth]{};
    bool found = false;
    SuccessorRows out;
    out.words = const_cast<u64*>(p.data);
    out.out_words = static_cast<u32>(p.stride);
    out.words_needed = a.words_needed;
    ActionWriter<OW> writer{t, p, a.views, out, row, derived, schema, li, a.numeric_error, p.words};
    u32 arity = 0;
    if (kind <= 1)
    {
        const u32* sc = t.schema + u64{schema} * k_sc_count;
        const u32* mx = t.matcher + u64{sc[a.witness ? k_sc_pre0 : k_sc_pre1]} * k_mc_count;
        arity = sc[k_sc_arity];
        const StateRef state{row, p.words, derived, p.derived_words, row + p.words};
        const u64* view = a.views.data + u64{li} * a.views.words;
        u32 bind[k_max_depth];
        const bool fc = kind == 1;
        auto run = [&](auto& emit)
        {
            if (fc && OW <= k_max_fc_ow)
                run_fc<OW, false, false, true>(t, mx, state, view, bind, emit);
            else
                run_fixed<OW, k_max_depth, false, false, true>(t, mx, state, view, bind, emit);
        };
        if (arity > 1 && a.canonical && device_sorts(mx[k_mc_flags], fc))
        {
            // the rank-th smallest key of a binding that applies (the keys order as the bindings do; arity * bits <= 64:
            // pick_keys_fit). A pass keeps the k_pick_keys smallest keys above the previous pass's, so a schema with
            // few successors is gone through window by window. With many, the passes grow with the rank; instead, while
            // the rank is beyond a window, a pass counts the bindings by their next k_pick_digit key bits and fixes
            // those bits to the value that holds the rank: as many passes as the key has bits for, whatever the rank.
            u32 bits = 1;
            while (bits < 32 && (u64{1} << bits) < t.num_objects)
                ++bits;
            union
            {
                u64 window[k_pick_keys];
                u32 counts[u32{1} << k_pick_digit];
            } kept{};
            u64 fixed = 0;
            u32 open = arity * bits;  // the key bits below the fixed ones
            u32 left = rank, digit = 0, m = 0;  // digit: the bits the pass counts by (0: the last pass)
            u64 above = 0;
            bool bounded = false;
            auto emit = [&](const u32* b)
            {
                u64 key = 0;
                for (u32 i = 0; i < arity; ++i)
                    key = (key << bits) | b[i];
                if (open < 64 && ((key ^ fixed) >> open) != 0)
                    return;
                if (digit)
                {
                    if (writer.collect(b))
                        ++kept.counts[(key >> (open - digit)) & ((u32{1} << digit) - 1)];
                    return;
                }
                if ((bounded && key <= above) || (m == k_pick_keys && key >= kept.window[m - 1]) || !writer.collect(b))
                    return;
                u32 j = m < k_pick_keys ? m++ : m - 1;
                for (; j > 0 && kept.window[j - 1] > key; --j)
                    kept.window[j] = kept.window[j - 1];
                kept.window[j] = key;
            };
            const bool count_first = a.counts[u64{li} * a.count_stride + schema] > k_pick_windows * k_pick_keys;
            while (count_first && left >= k_pick_keys && open)
            {
                digit = open < k_pick_digit ? open : k_pick_digit;
                for (u32 d = 0; d < (u32{1} << digit); ++d)
                    kept.counts[d] = 0;
                run(emit);
                u32 d = 0;
                while (d < (u32{1} << digit) && left >= kept.counts[d])
                    left -= kept.counts[d++];
                if (d == (u32{1} << digit))
                {
                    left = k_none;  // fewer bindings than the rank
                    break;
                }
                open -= digit;
                fixed |= u64{d} << open;
            }
            digit = 0;
            for (;;)
            {
                m = 0;
                run(emit);
                if (left < m)
                {
                    u64 key = kept.window[left];
                    for (u32 i = arity; i-- > 0; key >>= bits)
                        chosen[i] = static_cast<u32>(key & ((u64{1} << bits) - 1));
                    found = true;
                    break;
                }
                if (m < k_pick_keys)
                    break;
                left -= k_pick_keys;
                above = kept.window[m - 1];
                bounded = true;
            }
        }
        else
        {
            u32 seen = 0;
            auto emit = [&](const u32* b) -> bool
            {
                if (!writer.collect(b) || seen++ != rank)
                    return true;
                for (u32 i = 0; i < arity; ++i)
                    chosen[i] = b[i];
                found = true;
                return false;
            };
            run(emit);
        }
    }
    // the chosen binding's effects (the search ran the writer over other bindings since)
    writer.aux_value = 0;
    writer.aux_family = 0;
    if (!found || !writer.collect(chosen))
    {
        if (a.error)
            atomicOr(a.error, 2u);
        if (a.out_schema)
            a.out_schema[li] = -1;
        if (a.cost)
            a.cost[li] = 0.0f;
        return;
    }
    if (a.cost)
        a.cost[li] = numeric_move_cost(writer, t, k, schema, chosen, row + p.words,
                                       a.dynamic[u64{k} * a.m.num_schemas + schema] != 0, a.metrics, a.programs);
    if (a.out_schema)
        a.out_schema[li] = static_cast<i32>(schema);
    if (a.out_binding)
        for (u32 i = 0; i < a.label_width; ++i)
            a.out_binding[u64{li} * a.label_width + i] = i < arity ? static_cast<i32>(chosen[i]) : -1;
    writer.put(li);
    // the successor in the CPU encoding
    cpu_row(t, row, p.words, a.states + u64{li} * a.row_words, p.words, a.row_words);
}

/// One thread per row, over the rows of instances of width class n.ow: envk's label step with numeric values.
template<u32 OW>
__global__ void label_step(envk::LabelStep p, LabelNumeric n)
{
    u64 row[k_max_words], next[k_max_words];
    u32 bind[k_max_depth];
    for (u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x; i < p.rows; i += u64{gridDim.x} * blockDim.x)
    {
        u32 k = p.inst ? static_cast<u32>(p.inst[i]) : 0u;
        if (k >= p.instances)
            k = 0;  // launch_finish reports the task id
        const TaskView& t = p.views[k];
        if (t.ow != OW)
            continue;
        u8 st = envk::k_goal;
        if (!p.at_goal[i])
        {
            st = p.any[i * p.any_stride] ? envk::k_invalid : envk::k_stuck;
            const i32 sc = p.schema[i];
            if (st == envk::k_invalid && sc >= 0 && static_cast<u32>(sc) < t.num_schemas)
            {
                const u32 schema = static_cast<u32>(sc);
                const u32 arity = t.schema[u64{schema} * k_sc_count + k_sc_arity];
                bool ok = arity <= k_max_depth;
                for (u32 j = 0; j < arity && ok; ++j)
                {
                    bind[j] = static_cast<u32>(p.binding[i * p.binding_stride + j]);
                    ok = bind[j] < t.num_objects;
                }
                u64* x = p.states + i * n.row_words;
                const u32 nw = ok ? device_row(t, x, p.words, row) : 0u;
                if (ok && is_applicable(t, schema, bind, row, nw, nullptr, 0) &&
                    numeric_preconditions(t, schema, row, nw, bind))
                {
                    const Parents parents{row, 0, nw, 1, nullptr, 0};
                    const Views views{n.views.data ? n.views.data + i * n.views.words : nullptr, n.views.words};
                    SuccessorRows out;
                    out.words = next;
                    out.out_words = nw + t.numeric.slots;
                    ActionWriter<OW> writer{t, parents, views, out, row, nullptr, schema, 0, n.numeric_error, nw};
                    if (writer.collect(bind))
                    {
                        st = envk::k_ok;
                        if (writer.needed_words() > nw && p.error)
                            atomicOr(p.error, 8u);
                        if (n.cost)
                            n.cost[i] = numeric_move_cost(writer, t, k, schema, bind, row + nw,
                                                          n.dynamic[u64{k} * n.num_schemas + schema] != 0, n.metrics,
                                                          n.programs);
                        writer.put(0);
                        cpu_row(t, next, nw, x, p.words, n.row_words);
                        if (p.out_schema)
                            p.out_schema[i] = sc;
                        if (p.out_binding)
                            for (u32 j = 0; j < p.out_width; ++j)
                                p.out_binding[i * p.out_width + j] =
                                    j < p.label_width && j < arity ? static_cast<i32>(bind[j]) : -1;
                    }
                }
            }
        }
        if (p.draws)
            ++p.draws[i];
        p.status[i] = st;
    }
}
}  // namespace

cudaError_t launch_pick_multi(const Pick& p, cudaStream_t stream)
{
    if (!p.parents.rows)
        return cudaSuccess;
    if (!p.m.views || !p.m.inst || !p.m.fc_of || !p.parents.data || !p.schema || !p.rank || !p.counts || !p.states ||
        (p.cost && (!p.dynamic || !p.metrics || !p.programs)))
        return cudaErrorInvalidValue;
    const unsigned grid = static_cast<unsigned>((u64{p.parents.rows} + pick_block - 1) / pick_block);
    switch (p.m.ow)
    {
#define RUN(OW)                                                                                                     \
    case OW: pick_multi<OW><<<grid, pick_block, 0, stream>>>(p); break
        RUN(1); RUN(2); RUN(3); RUN(4); RUN(5); RUN(6); RUN(7); RUN(8);
#undef RUN
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}

cudaError_t launch_label_step(const envk::LabelStep& p, const LabelNumeric& n, cudaStream_t stream)
{
    if (!p.rows)
        return cudaSuccess;
    if (!p.states || !p.views || !p.at_goal || !p.any || !p.schema || (p.binding_stride && !p.binding) || !p.status ||
        (p.out_binding && p.out_width < p.label_width) || n.row_words < p.words ||
        (n.cost && (!n.dynamic || !n.metrics || !n.programs)))
        return cudaErrorInvalidValue;
    const unsigned grid = static_cast<unsigned>((p.rows + pick_block - 1) / pick_block);
    switch (n.ow)
    {
#define RUN(OW)                                                                                                     \
    case OW: label_step<OW><<<grid, pick_block, 0, stream>>>(p, n); break
        RUN(1); RUN(2); RUN(3); RUN(4); RUN(5); RUN(6); RUN(7); RUN(8);
#undef RUN
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
}  // namespace mymyr::cuda::numeric
