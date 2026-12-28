// The moves of the environment steps over numeric tables (include/mymyr/cuda/numeric_kernels.hpp, Pick): the successor
// of a picked (schema, rank), found by searching the row's bindings of the schema again. Compiled with --fmad=false, as
// numeric.cu.

#include "numeric_writer.cuh"

namespace mymyr::cuda::numeric
{
namespace
{
constexpr u32 pick_block = 128;
/// The keys a pass over the bindings keeps when the successors are numbered in the sorted order.
constexpr u32 k_pick_keys = 32;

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
            // the number-th smallest binding that applies, k_pick_keys of them per pass (the keys order as the
            // bindings do; arity * bits <= 64: pick_keys_fit)
            u32 bits = 1;
            while (bits < 32 && (u64{1} << bits) < t.num_objects)
                ++bits;
            u64 window[k_pick_keys];
            u64 above = 0;
            bool bounded = false;
            for (u32 left = rank;; left -= k_pick_keys)
            {
                u32 m = 0;
                auto emit = [&](const u32* b)
                {
                    u64 key = 0;
                    for (u32 i = 0; i < arity; ++i)
                        key = (key << bits) | b[i];
                    if ((bounded && key <= above) || (m == k_pick_keys && key >= window[m - 1]) || !writer.collect(b))
                        return;
                    u32 j = m < k_pick_keys ? m++ : m - 1;
                    for (; j > 0 && window[j - 1] > key; --j)
                        window[j] = window[j - 1];
                    window[j] = key;
                };
                run(emit);
                if (left < m)
                {
                    u64 key = window[left];
                    for (u32 i = arity; i-- > 0; key >>= bits)
                        chosen[i] = static_cast<u32>(key & ((u64{1} << bits) - 1));
                    found = true;
                    break;
                }
                if (m < k_pick_keys)
                    break;
                above = window[m - 1];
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
    {
        f32 cost;
        if (a.dynamic[u64{k} * a.m.num_schemas + schema])
        {
            // as heuristics::ActionCosts::step_cost over the step's writes: the sum of the increases of total-cost, the
            // change of the metric, or 1
            const Metric metric = a.metrics[k];
            f64 value = 1;
            if (metric.kind == 1)
                value = writer.aux_value;
            else if (metric.kind == 2)
            {
                const f64 before = numeric_eval(t.numeric, metric.begin, metric.end, row + p.words, nullptr, t.num_objects);
                const f64 after = numeric_eval(t.numeric, metric.begin, metric.end, writer.values, nullptr, t.num_objects);
                value = 0.0 + (after - before);
            }
            cost = static_cast<f32>(value);
        }
        else
            cost = costs::step_at(a.programs, nullptr, nullptr, k, schema, chosen);
        a.cost[li] = cost;
    }
    if (a.out_schema)
        a.out_schema[li] = static_cast<i32>(schema);
    if (a.out_binding)
        for (u32 i = 0; i < a.label_width; ++i)
            a.out_binding[u64{li} * a.label_width + i] = i < arity ? static_cast<i32>(chosen[i]) : -1;
    writer.put(li);
    // the successor in the CPU encoding
    u64* y = a.states + u64{li} * a.row_words;
    for (u32 w = 0; w < p.words; ++w)
        y[w] = row[w];
    for (u32 w = p.words; w < a.row_words; ++w)
        y[w] = 0;
    for (u32 slot = 0; slot < t.numeric.slots; ++slot)
        if (t.numeric.storage)
            y[p.words + (slot >> 1)] |=
                u64{static_cast<u32>(static_cast<i32>(numeric_value(row + p.words, slot)))} << ((slot & 1) * 32);
        else
            y[p.words + slot] = row[p.words + slot];
}
}  // namespace

cudaError_t launch_pick_multi(const Pick& p, cudaStream_t stream)
{
    if (!p.parents.rows)
        return cudaSuccess;
    if (!p.m.views || !p.m.inst || !p.m.fc_of || !p.parents.data || !p.schema || !p.rank || !p.states ||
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
}  // namespace mymyr::cuda::numeric
