// Numeric successors of rows of several instances of a task table (include/mymyr/cuda/numeric_kernels.hpp, "tables"):
// the kernels of numeric.cu with the instance resolved per thread, the conversion of each row by its instance's slots
// and the goal tests of the successors. Compiled with --fmad=false, as numeric.cu.

#include "numeric_writer.cuh"

namespace mymyr::cuda::numeric
{
namespace
{
constexpr u32 multi_block = 128;

unsigned multi_grid(u64 n) { return static_cast<unsigned>((n + multi_block - 1) / multi_block); }

/// One thread per (launch position, schema), over the rows of m.ow: the row and its instance by multi_row, the
/// instance's matcher of the schema by m.fc_of. The counts of row li are counts[li * stride + schema].
template<u32 OW, bool Write>
__global__ void successors_multi(Multi m, Parents p, Views v, u32 witness, u32 canonical, const u32* offsets,
                                 u32* counts, u64 stride, Labels labels, SuccessorRows out, u32 atoms, u32* error)
{
    const u64 at = u64{blockIdx.x} * blockDim.x + threadIdx.x;
    const u32 S = m.num_schemas, schema = static_cast<u32>(at % S);
    const u64 j = at / S;
    const u32 live = p.rows_dev && *p.rows_dev < p.rows ? *p.rows_dev : p.rows;
    if (j >= live || (Write && labels.live && !*labels.live))
        return;
    u32 li, k;
    if (!multi_row<OW>(m, j, li, k))
        return;
    const u32 kind = m.fc_of[u64{k} * S + schema];
    const u32 segment = static_cast<u32>(li * stride) + schema;
    if (kind > 1)
    {
        if constexpr (!Write)
            counts[segment] = 0;  // never applicable
        return;
    }
    successors_of<OW, Write>(m.views[k], p, v, out, atoms, labels, li, schema, segment, kind == 1, witness != 0,
                             canonical != 0, offsets, counts, error);
}

/// Row i by the slots of the instance ids[i]: to the device's doubles, or back to the CPU encoding. A row without an
/// instance (an id outside the table) is zero.
__global__ void convert_multi(const TaskView* views, u32 instances, const i32* ids, const u64* src, u64 ss, u32 sw,
                              u64* dst, u64 ds, u32 dw, u64 n, bool to_device)
{
    const u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u64* x = src + i * ss;
    u64* y = dst + i * ds;
    for (u64 w = 0; w < ds; ++w) y[w] = 0;
    const u32 k = static_cast<u32>(ids[i]);
    if (k >= instances)
        return;
    for (u32 w = 0; w < dw && w < sw; ++w) y[w] = x[w];
    const auto& num = views[k].numeric;
    for (u32 slot = 0; slot < num.slots; ++slot)
        if (to_device)
        {
            const f64 value = num.storage ? static_cast<f64>(static_cast<i32>(
                                                static_cast<u32>(x[sw + (slot >> 1)] >> ((slot & 1) * 32))))
                                          : numeric_value(x + sw, slot);
            y[dw + slot] = numeric_bits(value);
        }
        else if (num.storage)
            y[dw + (slot >> 1)] |= u64{static_cast<u32>(static_cast<i32>(numeric_value(x + sw, slot)))}
                                   << ((slot & 1) * 32);
        else
            y[dw + slot] = x[sw + slot];
}

/// The goal flags of successor rows in the device's format, row i of the instance ids[i] (no instance: unchanged).
__global__ void goals_multi(const TaskView* views, u32 instances, const i32* ids, const u64* rows, u64 stride,
                            u32 words, u64 n, const u64* derived, u32 derived_words, u8* flags, const u32* live)
{
    const u64 i = u64{blockIdx.x} * blockDim.x + threadIdx.x;
    if (i >= n || (live && !*live)) return;
    const u32 k = static_cast<u32>(ids[i]);
    if (k >= instances)
        return;
    const TaskView& t = views[k];
    const u64* state = rows + i * stride;
    const u64* der = derived ? derived + i * derived_words : nullptr;
    bool ok = goal_holds(t, state, words, der, derived_words);
    for (u32 g = 0; g < t.numeric.goal_count && ok; ++g)
        ok = numeric_holds(t.numeric, t.numeric.goal_begin + g, state + words, nullptr, t.num_objects);
    flags[i] = ok;
}

__global__ void status_of(const u32* error, u32* live, u32* status)
{
    if (*error && !(*status & 2u))
    {
        *status |= 6u;
        *live = 0;
    }
}

template<bool Write>
cudaError_t launch_multi(const Multi& m, Parents p, Views v, bool witness, bool canonical, const u32* offsets,
                         u32* counts, u64 count_stride, Labels labels, SuccessorRows out, u32 atoms, u32* error,
                         cudaStream_t stream)
{
    if (!p.rows || !m.num_schemas) return cudaSuccess;
    const u64 n = u64{p.rows} * m.num_schemas;
    switch (m.ow)
    {
#define RUN(OW)                                                                                                     \
    case OW:                                                                                                        \
        successors_multi<OW, Write><<<multi_grid(n), multi_block, 0, stream>>>(                                   \
            m, p, v, witness, canonical, offsets, counts, count_stride, labels, out, atoms, error);                 \
        break
        RUN(1); RUN(2); RUN(3); RUN(4); RUN(5); RUN(6); RUN(7); RUN(8);
#undef RUN
        default: return cudaErrorInvalidValue;
    }
    return cudaGetLastError();
}
}  // namespace

cudaError_t launch_count_multi(const Multi& m, Parents p, Views v, bool witness, bool canonical, u32* counts,
                               u64 count_stride, u32* error, cudaStream_t stream)
{
    return launch_multi<false>(m, p, v, witness, canonical, nullptr, counts, count_stride, {}, {}, 0, error, stream);
}

cudaError_t launch_write_multi(const Multi& m, Parents p, Views v, bool witness, bool canonical, const u32* offsets,
                               Labels labels, SuccessorRows out, u32 atoms, u32* error, cudaStream_t stream)
{
    return launch_multi<true>(m, p, v, witness, canonical, offsets, nullptr, m.num_schemas, labels, out, atoms, error,
                              stream);
}

cudaError_t launch_convert_multi(const TaskView* views, u32 instances, const i32* ids, const u64* src, u64 src_stride,
                                 u32 src_words, u64* dst, u64 dst_stride, u32 dst_words, u64 rows, bool to_device,
                                 cudaStream_t stream)
{
    if (rows)
        convert_multi<<<multi_grid(rows), multi_block, 0, stream>>>(views, instances, ids, src, src_stride, src_words,
                                                                   dst, dst_stride, dst_words, rows, to_device);
    return cudaGetLastError();
}

cudaError_t launch_goals_multi(const TaskView* views, u32 instances, const i32* ids, const u64* states, u64 stride,
                               u32 words, u64 n, const u64* derived, u32 derived_words, u8* flags, const u32* live,
                               cudaStream_t stream)
{
    if (n)
        goals_multi<<<multi_grid(n), multi_block, 0, stream>>>(views, instances, ids, states, stride, words, n, derived,
                                                              derived_words, flags, live);
    return cudaGetLastError();
}

cudaError_t launch_status(const u32* error, u32* live, u32* status, cudaStream_t stream)
{
    status_of<<<1, 1, 0, stream>>>(error, live, status);
    return cudaGetLastError();
}
}  // namespace mymyr::cuda::numeric
