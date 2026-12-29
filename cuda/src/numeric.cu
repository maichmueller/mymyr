#include "numeric_writer.cuh"
#include "mymyr/cuda/goal_kernels.hpp"

namespace mymyr::cuda::numeric
{
namespace
{
constexpr u32 block = 128;

unsigned grid(u64 n) { return static_cast<unsigned>((n + block - 1) / block); }

template<u32 OW, bool Write>
__global__ void successors(TaskView t, Parents p, Views v, SchemaSet set, const u32* offsets, u32* counts,
                          Labels labels, SuccessorRows out, u32* error)
{
    const u64 at = u64{blockIdx.x} * blockDim.x + threadIdx.x;
    const u32 si = static_cast<u32>(at % set.count), parent = static_cast<u32>(at / set.count);
    const u32 live = p.rows_dev && *p.rows_dev < p.rows ? *p.rows_dev : p.rows;
    if (parent >= live || (Write && labels.live && !*labels.live))
        return;
    const u32 schema = set.schemas[si];
    successors_of<OW, Write>(t, p, v, out, out.out_words - t.numeric.slots, labels, parent, schema,
                             parent * set.num_schemas + schema, set.fc != 0, set.witness != 0, set.canonical != 0,
                             offsets, counts, error);
}

template<u32 OW>
__global__ void ground_labels(TaskView t, Parents p, Views v, kernels::DeviceLabels labels, u8* applicable,
                             u64* successors, u32 out_words, u32* status, u32* error)
{
    const u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= labels.count) return;
    u32 bind[k_max_depth];
    const u32 parent = labels.state_index[i], schema = labels.schema[i];
    bool ok = parent < p.rows && schema < t.num_schemas;
    const u32* sc = ok ? t.schema + u64{schema} * k_sc_count : nullptr;
    ok &= sc && sc[k_sc_arity] <= k_max_depth && sc[k_sc_arity] <= labels.width;
    if (ok)
        for (u32 j = 0; j < sc[k_sc_arity]; ++j)
        {
            bind[j] = labels.binding[i * labels.width + j];
            ok &= bind[j] < t.num_objects;
        }
    u32 code = k_none;
    if (ok)
    {
        const u64* row = p.data + u64{parent} * p.stride;
        const u64* derived = p.derived ? p.derived + u64{parent} * p.derived_words : nullptr;
        ok = is_applicable(t, schema, bind, row, p.words, derived, p.derived_words);
        const u32* matcher = t.numeric.matcher + u64{sc[k_sc_pre1]} * 8;
        for (u32 j = 0; j < matcher[1] && ok; ++j)
            ok = numeric_holds(t.numeric, matcher[0] + j, row + p.words, bind, t.num_objects);
        for (u32 j = 0; j < matcher[3] && ok; ++j)
            ok = numeric_holds(t.numeric, matcher[2] + j, row + p.words, bind, t.num_objects);
        const SuccessorRows out{successors, out_words};
        ActionWriter<OW> writer{t, p, v, out, row, derived, schema, parent, error, out_words - t.numeric.slots};
        if (ok) ok = writer.collect(bind);
        if (ok)
        {
            code = k_apply_ok;
            if (successors)
            {
                if (writer.missing_atom) code = k_apply_no_slot;
                else
                    for (u32 w = out_words - t.numeric.slots; w < k_max_words; ++w)
                        if (((w < p.words ? row[w] : 0) & ~writer.dels[w]) | writer.adds[w])
                            code = k_apply_width;
                if (code == k_apply_ok) writer.put(i);
            }
        }
    }
    if (applicable) applicable[i] = ok;
    if (status) status[i] = code;
    if (successors && code != k_apply_ok)
        for (u32 w = 0; w < out_words; ++w) successors[i * out_words + w] = 0;
}

template<u32 OW>
__global__ void costs(TaskView t, Metric metric, Parents p, Views v, Labels labels, const f64* parent_g,
                      u64 n, f64* next_g, u32* error)
{
    const u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u32 parent = labels.parent[i], schema = labels.schema[i];
    const u64* row = p.data + u64{parent} * p.stride;
    const u64* derived = p.derived ? p.derived + u64{parent} * p.derived_words : nullptr;
    ActionWriter<OW> writer{t, p, v, {}, row, derived, schema, parent, error};
    writer.aux_value = parent_g[parent];
    if (!writer.collect(labels.binding + i * labels.label_width))
    {
        atomicOr(error, 2u);
        return;
    }
    next_g[i] = metric.kind == 0 ? parent_g[parent] + 1 :
                metric.kind == 1 ? writer.aux_value :
                numeric_eval(t.numeric, metric.begin, metric.end, writer.values, nullptr, t.num_objects);
}

__global__ void metrics(TaskView t, Metric metric, const u64* rows, u64 stride, u32 words, u64 n, f64* out)
{
    const u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = numeric_eval(t.numeric, metric.begin, metric.end, rows + i * stride + words, nullptr, t.num_objects);
}

__global__ void goals(TaskView t, Parents p, u32* count, const u32* order, u64 n, u8* flags)
{
    const u64 index = u64{blockIdx.x} * blockDim.x + threadIdx.x;
    if (index >= n) return;
    const u32 live = p.rows_dev && *p.rows_dev < p.rows ? *p.rows_dev : p.rows;
    const u64 row = order ? order[index] : index;
    bool ok = row < live;
    if (ok)
    {
        const u64* state = p.data + row * p.stride;
        const u64* der = p.derived ? p.derived + row * p.derived_words : nullptr;
        ok = goal_holds(t, state, p.words, der, p.derived_words);
        for (u32 i = 0; i < t.numeric.goal_count && ok; ++i)
            ok = numeric_holds(t.numeric, t.numeric.goal_begin + i, state + p.words, nullptr, t.num_objects);
    }
    if (flags) flags[index] = ok;
    if (ok && count)
    {
        atomicAdd(count, 1u);
        atomicMin(count + 1, static_cast<u32>(index));
    }
}

__global__ void convert(TaskView t, const u64* src, u64 ss, u32 sw, u64* dst, u64 ds, u32 dw, u64 n, bool to_device)
{
    const u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u64* x = src + i * ss;
    u64* y = dst + i * ds;
    for (u32 w = 0; w < dw; ++w) y[w] = w < sw ? x[w] : 0;
    const auto& num = t.numeric;
    if (to_device)
        for (u32 k = 0; k < num.slots; ++k)
        {
            const f64 value = num.storage ? static_cast<f64>(static_cast<i32>(static_cast<u32>(x[sw + (k >> 1)] >> ((k & 1) * 32))))
                                          : numeric_value(x + sw, k);
            y[dw + k] = numeric_bits(value);
        }
    else
    {
        const u32 nw = num.storage ? (num.slots + 1) / 2 : num.slots;
        for (u32 k = 0; k < nw; ++k) y[dw + k] = 0;
        for (u32 k = 0; k < num.slots; ++k)
            if (num.storage)
                y[dw + (k >> 1)] |= u64{static_cast<u32>(static_cast<i32>(numeric_value(x + sw, k)))} << ((k & 1) * 32);
            else
                y[dw + k] = x[sw + k];
    }
}

template<bool Write>
cudaError_t launch(TaskView t, Parents p, Views v, SchemaSet set, const u32* offsets, u32* counts,
                   Labels labels, SuccessorRows out, u32* error, cudaStream_t stream)
{
    if (!p.rows || !set.count) return cudaSuccess;
    const u64 n = u64{p.rows} * set.count;
    switch (t.ow)
    {
#define RUN(OW) case OW: successors<OW, Write><<<grid(n), block, 0, stream>>>(t, p, v, set, offsets, counts, labels, out, error); break
        RUN(1); RUN(2); RUN(3); RUN(4); RUN(5); RUN(6); RUN(7); RUN(8);
#undef RUN
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
}  // namespace

cudaError_t launch_count(TaskView t, Parents p, Views v, SchemaSet schemas, u32* counts, u32* error, cudaStream_t stream)
{
    return launch<false>(t, p, v, schemas, nullptr, counts, {}, {}, error, stream);
}
cudaError_t launch_write(TaskView t, Parents p, Views v, SchemaSet schemas, const u32* offsets, Labels labels,
                         SuccessorRows out, u32* error, cudaStream_t stream)
{
    return launch<true>(t, p, v, schemas, offsets, nullptr, labels, out, error, stream);
}
cudaError_t launch_labels(TaskView t, Parents p, Views v, kernels::DeviceLabels labels, u8* applicable,
                          u64* successors, u32 out_words, u32* status, u32* error, cudaStream_t stream)
{
    if (!labels.count) return cudaSuccess;
    if (successors && out_words < t.numeric.slots) return cudaErrorInvalidValue;
    switch (t.ow)
    {
#define RUN(OW) case OW: ground_labels<OW><<<grid(labels.count), block, 0, stream>>>(t, p, v, labels, applicable, successors, out_words, status, error); break
        RUN(1); RUN(2); RUN(3); RUN(4); RUN(5); RUN(6); RUN(7); RUN(8);
#undef RUN
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
cudaError_t launch_costs(TaskView t, Metric metric, Parents p, Views v, Labels labels, const f64* parent_g,
                         u64 n, f64* next_g, u32* error, cudaStream_t stream)
{
    if (!n) return cudaSuccess;
    switch (t.ow)
    {
#define RUN(OW) case OW: costs<OW><<<grid(n), block, 0, stream>>>(t, metric, p, v, labels, parent_g, n, next_g, error); break
        RUN(1); RUN(2); RUN(3); RUN(4); RUN(5); RUN(6); RUN(7); RUN(8);
#undef RUN
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
cudaError_t launch_metric(TaskView t, Metric metric, const u64* rows, u64 stride, u32 words, u64 n, f64* out,
                          cudaStream_t stream)
{
    if (n) metrics<<<grid(n), block, 0, stream>>>(t, metric, rows, stride, words, n, out);
    return cudaGetLastError();
}
cudaError_t launch_goals(TaskView t, Parents p, u32* count, const u32* order, u64 n, u8* flags, cudaStream_t stream)
{
    if (n) goals<<<grid(n), block, 0, stream>>>(t, p, count, order, n, flags);
    return cudaGetLastError();
}
cudaError_t launch_convert(TaskView t, const u64* src, u64 ss, u32 sw, u64* dst, u64 ds, u32 dw, u64 n,
                           bool to_device, cudaStream_t stream)
{
    if (n) convert<<<grid(n), block, 0, stream>>>(t, src, ss, sw, dst, ds, dw, n, to_device);
    return cudaGetLastError();
}
}  // namespace mymyr::cuda::numeric

namespace mymyr::cuda::goal
{
namespace
{
__global__ void flags(View goals, lifted::Parents parents, const u32* row_goals, const u32* order,
                      u64 row_count, u64 n, u8* out)
{
    const u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= n) return;
    out[i] = 0;
    const u64 row_id = order ? order[i] : i;
    if (row_id >= row_count) return;
    const u32 id = row_goals[row_id];
    if (id >= goals.count) return;
    const u64* row = parents.data + i * parents.stride;
    for (u32 w = 0; w < goals.words; ++w)
    {
        const u64 value = w < parents.words ? row[w] : 0;
        const u64 pos = goals.positive[u64{id} * goals.words + w], neg = goals.negative[u64{id} * goals.words + w];
        if ((value & pos) != pos || (value & neg)) return;
    }
    for (u32 w = 0; w < goals.derived_words; ++w)
    {
        const u64 value = parents.derived && w < parents.derived_words ? parents.derived[i * parents.derived_words + w] : 0;
        const u64 pos = goals.derived_positive[u64{id} * goals.derived_words + w],
                  neg = goals.derived_negative[u64{id} * goals.derived_words + w];
        if ((value & pos) != pos || (value & neg)) return;
    }
    for (u32 check = goals.offsets[id]; check < goals.offsets[id + 1]; ++check)
        if (!rl::dev::numeric_holds(goals.numeric, check, row + parents.words, nullptr, 0)) return;
    out[i] = 1;
}
}  // namespace

cudaError_t launch_flags(View goals, lifted::Parents parents, const u32* row_goals, const u32* order,
                          u64 row_count, u64 n, u8* out, cudaStream_t stream)
{
    if (n && (!row_goals || !out)) return cudaErrorInvalidValue;
    if (n) flags<<<static_cast<unsigned>((n + 127) / 128), 128, 0, stream>>>(goals, parents, row_goals, order, row_count, n, out);
    return cudaGetLastError();
}
}  // namespace mymyr::cuda::goal
