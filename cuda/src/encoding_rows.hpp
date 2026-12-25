#pragma once
#include "mymyr/cuda/encoding_types.hpp"
#include <cuda_runtime_api.h>
namespace mymyr::cuda
{
cudaError_t launch_append_rows(const DeviceEncodeInput& input, const DeviceEncodeInput& ring, u64* status, cudaStream_t stream);
cudaError_t launch_clear_rows(u64* status, u64 capacity, bool overflow, cudaStream_t stream);

/// How a column of a definition's inputs in a device ring takes an appended row.
enum class RingColumnKind : u32
{
    Row,    // `units` 32-bit units of the row (zeros for a missing input)
    Items,  // per item of a sequence `units` units, gathered into logical order (oldest first) from its ring head
    Count,  // a sequence's or object rows' count: the source's, -1 for one the encode refuses, 0 for a missing input
    Head,   // a sequence's ring head: 0, its items being in logical order
};

/// A column of the inputs of a definition in a device ring (DeviceRowStream): appended row `row` of `src` (row stride
/// `src_row` units; a sequence's items `src_item` units apart, `src_items` of them, with the source's `count` and ring
/// `head`, null: in order) goes to ring row `at` of `dst` (row stride `dst_row` units; a sequence's ring holds
/// `dst_items` items). A count is refused (-1) when it is outside [0, src_items] or its head outside [0, src_items) (a
/// sequence without fields, dst_items 0: below 0). With `offsets` in place of `count`, appended row `row` has the items
/// [offsets[row], offsets[row + 1]) of the `src_items` that `src` has, without a row stride; their number is refused
/// when they are no range of them or more than `dst_items`.
struct RingColumn
{
    const u32* src = nullptr;
    u32* dst = nullptr;
    u64 src_row = 0;
    u64 src_item = 0;
    u64 dst_row = 0;
    const i32* count = nullptr;
    const i32* head = nullptr;
    const i32* offsets = nullptr;
    u32 units = 0;
    u32 src_items = 0;
    u32 dst_items = 0;
    RingColumnKind kind = RingColumnKind::Row;
};

/// The items of a sequence without fields: the bound of its count.
inline constexpr u64 k_fieldless_items = 0x7fffffffu;

/// The columns one append launch copies, by value within the portable parameter budget.
inline constexpr u32 k_ring_columns = 40;
struct RingColumns
{
    RingColumn column[k_ring_columns];
    u32 count = 0;
};

/// Copies the columns of `rows` appended rows into the ring of `capacity` rows at its tail (status: head, live rows),
/// when they fit; launched before launch_append_rows, which commits the append.
cudaError_t launch_append_inputs(const RingColumns& columns, u64 rows, u64 capacity, const u64* status,
                                 cudaStream_t stream);
}
