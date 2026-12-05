#include "encoding_rows.hpp"

#include <stdexcept>

namespace mymyr::cuda
{
namespace
{
constexpr unsigned k_append_threads = 256;
constexpr unsigned k_append_warps = k_append_threads / 32;
/// A grid large enough to keep the copy at memory speed; its warps stride over the rows.
constexpr u64 k_append_blocks = 2048;

__device__ bool fits(const u64* status, u64 rows, u64 capacity)
{
    const u64 tail = status[1];
    return tail <= capacity && rows <= capacity - tail;
}

__device__ void copy_column(const u64* src, u64 stride, u32 width, const u64* dst, u64 dst_stride, u64 row, u64 at,
                            u32 lane)
{
    auto* output = const_cast<u64*>(dst);
    for (u32 word = lane; word < width; word += 32)
        output[at * dst_stride + word] = src[row * stride + word];
}

/// Row `row` of the constant literals `src` (none: rows null) into ring row `at` of `dst`, padded with -1 rows to the
/// ring's capacity of literals (the append checked that `src` is as wide and holds at most as many).
__device__ void copy_constants(const encoding::ConstantInput& src, const encoding::ConstantInput& dst, u64 row, u64 at,
                               u32 lane)
{
    i32* output = const_cast<i32*>(dst.rows) + at * dst.stride;
    const u64 given = src.rows ? u64{src.capacity} * src.width : 0;
    const u64 entries = u64{dst.capacity} * dst.width;
    for (u64 i = lane; i < entries; i += 32)
        output[i] = i < given ? src.rows[row * src.stride + i] : -1;
}

/// Layer masks `words` wide: row `row` of `src` (null: none; `given` layers) into ring row `at` of `dst` (`layers`
/// layers), its layers first and zero masks after them.
__device__ void copy_steps(const u64* src, u64 src_stride, u32 given, const u64* dst, u64 dst_stride, u32 layers,
                           u32 words, u64 row, u64 at, u32 lane)
{
    u64* output = const_cast<u64*>(dst) + at * dst_stride;
    const u64 copied = src ? u64{given} * words : 0;
    const u64 entries = u64{layers} * words;
    for (u64 i = lane; i < entries; i += 32)
        output[i] = i < copied ? src[row * src_stride + i] : 0;
}

/// The history steps of row `row` of `src` (none: no steps) into ring row `at` of `dst` (the append checked that the
/// ring holds as many steps, as wide): the row's steps first, then padding (zero masks and dt, no action), and its
/// valid steps, -1 for a count outside [0, its steps] (which the encode refuses as it refuses that count).
__device__ void copy_history(const encoding::HistoryInput& src, const encoding::HistoryInput& dst, u64 row, u64 at,
                             u32 lane)
{
    const encoding::LayerInput &s = src.masks, &d = dst.masks;
    const u32 given = s.layers;
    if (d.pos)
    {
        copy_steps(s.pos, s.stride, given, d.pos, d.stride, d.layers, d.words, row, at, lane);
        copy_steps(s.neg, s.stride, given, d.neg, d.stride, d.layers, d.words, row, at, lane);
    }
    if (d.derived_pos)
    {
        copy_steps(s.derived_pos, s.derived_stride, given, d.derived_pos, d.derived_stride, d.layers, d.derived_words, row,
                   at, lane);
        copy_steps(s.derived_neg, s.derived_stride, given, d.derived_neg, d.derived_stride, d.layers, d.derived_words, row,
                   at, lane);
    }
    i32* dt = const_cast<i32*>(dst.dt) + at * d.layers;
    i32* schema = const_cast<i32*>(dst.action_schema);
    for (u32 k = lane; k < d.layers; k += 32)
    {
        const bool step = k < given;
        dt[k] = step && src.dt ? src.dt[row * given + k] : 0;
        if (schema)
            schema[at * d.layers + k] = step && src.action_schema ? src.action_schema[row * given + k] : -1;
    }
    if (dst.action_binding)
    {
        i32* binding = const_cast<i32*>(dst.action_binding) + at * d.layers * dst.action_width;
        const u64 copied = src.action_schema && src.action_binding ? u64{given} * src.action_width : 0;
        const u64 entries = u64{d.layers} * dst.action_width;
        for (u64 i = lane; i < entries; i += 32)
            binding[i] = i < copied ? src.action_binding[row * copied + i] : -1;
    }
    if (lane == 0)
    {
        const i32 count = src.count ? src.count[row] : static_cast<i32>(given);
        const_cast<i32*>(dst.count)[at] = count < 0 || static_cast<u32>(count) > given ? -1 : count;
    }
}

/// The copy of an append that fits: a warp per row, its lanes over the row's words, the warps striding over the rows.
/// The tail stays as it is (append_commit_kernel advances it after the copy).
__global__ void __launch_bounds__(k_append_threads) append_copy_kernel(DeviceEncodeInput in, DeviceEncodeInput ring,
                                                                       const u64* status)
{
    if (!fits(status, in.graphs, ring.graphs))
        return;
    u64 first = status[0] % ring.graphs + status[1] % ring.graphs;
    if (first >= ring.graphs)
        first -= ring.graphs;
    const u32 lane = threadIdx.x & 31u;
    const u64 warps = u64{gridDim.x} * k_append_warps;
    for (u64 row = u64{blockIdx.x} * k_append_warps + (threadIdx.x >> 5); row < in.graphs; row += warps)
    {
        u64 at = first + row;
        if (at >= ring.graphs)
            at -= ring.graphs;
        copy_column(in.states, in.state_stride, u64{ring.state_words} + ring.numeric_words, ring.states, ring.state_stride, row, at, lane);
        if (ring.derived)
            copy_column(in.derived, in.derived_stride, static_cast<u32>(ring.derived_stride), ring.derived,
                        ring.derived_stride, row, at, lane);
        if (ring.goal_pos)
        {
            copy_column(in.goal_pos, in.goal_stride, ring.goal_words, ring.goal_pos, ring.goal_stride, row, at, lane);
            copy_column(in.goal_neg, in.goal_stride, ring.goal_words, ring.goal_neg, ring.goal_stride, row, at, lane);
        }
        if (ring.goal_derived_pos)
        {
            copy_column(in.goal_derived_pos, in.goal_derived_stride, ring.goal_derived_words, ring.goal_derived_pos,
                        ring.goal_derived_stride, row, at, lane);
            copy_column(in.goal_derived_neg, in.goal_derived_stride, ring.goal_derived_words, ring.goal_derived_neg,
                        ring.goal_derived_stride, row, at, lane);
        }
        if (ring.goal_constants.rows)
            copy_constants(in.goal_constants, ring.goal_constants, row, at, lane);
        if (ring.history.masks.layers)
            copy_history(in.history, ring.history, row, at, lane);
        if (lane == 0)
            const_cast<i32*>(ring.task_ids)[at] = in.task_ids ? in.task_ids[row] : 0;
    }
}

/// Whether a count and ring head are taken (RingColumn): a count in [0, src_items] and a head in [0, src_items); for
/// a column whose ring holds no items or rows (dst_items 0: a sequence without fields) a count of at least 0.
__device__ bool taken(const RingColumn& c, u64 row)
{
    const i32 n = c.count[row];
    if (c.src_items == 0)
        return c.dst_items == 0 ? n >= 0 : n == 0;
    const i32 h = c.head ? c.head[row] : 0;
    return n >= 0 && static_cast<u32>(n) <= c.src_items && h >= 0 && static_cast<u32>(h) < c.src_items;
}

/// The copy of the input columns of an append that fits: a warp per row, its lanes over the row's units.
__global__ void __launch_bounds__(k_append_threads) append_inputs_kernel(RingColumns columns, u64 rows, u64 capacity,
                                                                         const u64* status)
{
    if (!fits(status, rows, capacity))
        return;
    u64 first = status[0] % capacity + status[1] % capacity;
    if (first >= capacity)
        first -= capacity;
    const u32 lane = threadIdx.x & 31u;
    const u64 warps = u64{gridDim.x} * k_append_warps;
    for (u64 row = u64{blockIdx.x} * k_append_warps + (threadIdx.x >> 5); row < rows; row += warps)
    {
        u64 at = first + row;
        if (at >= capacity)
            at -= capacity;
        for (u32 k = 0; k < columns.count; ++k)
        {
            const RingColumn& c = columns.column[k];
            u32* dst = c.dst + at * c.dst_row;
            switch (c.kind)
            {
            case RingColumnKind::Row:
                for (u32 u = lane; u < c.units; u += 32)
                    dst[u] = c.src ? c.src[row * c.src_row + u] : 0u;
                break;
            case RingColumnKind::Count:
                if (lane == 0)
                    dst[0] = !c.count ? 0u : taken(c, row) ? static_cast<u32>(c.count[row]) : ~0u;
                break;
            case RingColumnKind::Head:
                if (lane == 0)
                    dst[0] = 0u;
                break;
            case RingColumnKind::Items:
            {
                const bool valid = c.src && c.count && taken(c, row);
                const u32 n = valid ? static_cast<u32>(c.count[row]) : 0u;
                const u32 h = valid && c.head ? static_cast<u32>(c.head[row]) : 0u;
                const u64 units = u64{c.dst_items} * c.units;
                for (u64 i = lane; i < units; i += 32)
                {
                    const u32 p = static_cast<u32>(i / c.units), u = static_cast<u32>(i % c.units);
                    u32 item = h + p;
                    if (item >= c.src_items)
                        item -= c.src_items;
                    dst[i] = p < n ? c.src[row * c.src_row + item * c.src_item + u] : 0u;
                }
                break;
            }
            }
        }
    }
}

/// One thread after the copy: the new tail, or the sticky overflow flag for an append that did not fit.
__global__ void append_commit_kernel(u64 rows, u64 capacity, u64* status)
{
    if (fits(status, rows, capacity))
        status[1] += rows;
    else
        status[2] = 1;
}

__global__ void clear_kernel(u64* status, u64 capacity, bool overflow)
{
    status[0] = (status[0] + status[1]) % capacity;
    status[1] = 0;
    if (overflow) status[2] = 0;
}
}

cudaError_t launch_append_rows(const DeviceEncodeInput& in, const DeviceEncodeInput& ring, u64* status, cudaStream_t stream)
{
    const u64 wanted = (in.graphs + k_append_warps - 1) / k_append_warps;
    const unsigned blocks = static_cast<unsigned>(wanted < k_append_blocks ? wanted : k_append_blocks);
    append_copy_kernel<<<blocks, k_append_threads, 0, stream>>>(in, ring, status);
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        return e;
    append_commit_kernel<<<1, 1, 0, stream>>>(in.graphs, ring.graphs, status);
    return cudaGetLastError();
}
cudaError_t launch_append_inputs(const RingColumns& columns, u64 rows, u64 capacity, const u64* status,
                                 cudaStream_t stream)
{
    const u64 wanted = (rows + k_append_warps - 1) / k_append_warps;
    const unsigned blocks = static_cast<unsigned>(wanted < k_append_blocks ? wanted : k_append_blocks);
    append_inputs_kernel<<<blocks, k_append_threads, 0, stream>>>(columns, rows, capacity, status);
    return cudaGetLastError();
}
cudaError_t launch_clear_rows(u64* status, u64 capacity, bool overflow, cudaStream_t stream)
{
    clear_kernel<<<1, 1, 0, stream>>>(status, capacity, overflow);
    return cudaGetLastError();
}
}
