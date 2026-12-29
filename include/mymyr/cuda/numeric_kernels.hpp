#pragma once
// Numeric lifted successors. Parents expose atom words followed by one canonical double per fluent slot; successor
// rows contain out_words - numeric.slots atom words followed by the same numeric block.

#include "mymyr/cuda/cost_program.hpp"
#include "mymyr/cuda/env_kernels.hpp"
#include "mymyr/cuda/lifted.hpp"
#include "mymyr/cuda/kernels.hpp"

namespace mymyr::cuda::numeric
{
cudaError_t launch_count(rl::dev::TaskView task, lifted::Parents parents, lifted::Views views,
                         lifted::SchemaSet schemas, u32* counts, u32* error, cudaStream_t stream);
cudaError_t launch_write(rl::dev::TaskView task, lifted::Parents parents, lifted::Views views,
                         lifted::SchemaSet schemas, const u32* offsets, lifted::Labels labels,
                         lifted::SuccessorRows out, u32* error, cudaStream_t stream);
cudaError_t launch_goals(rl::dev::TaskView task, lifted::Parents parents, u32* count,
                         const u32* order, u64 n, u8* flags, cudaStream_t stream);
/// Numeric applicability and optional successors for ground labels. Outputs use the internal double tail.
cudaError_t launch_labels(rl::dev::TaskView task, lifted::Parents parents, lifted::Views views,
                          kernels::DeviceLabels labels, u8* applicable, u64* successors, u32 out_words,
                          u32* status, u32* error, cudaStream_t stream);
/// Metric values of labelled successors, preserving ordered auxiliary writes. Parent labels are chunk-local.
struct Metric
{
    u32 kind = 0;  // 0 unit, 1 total-cost, 2 state metric
    u32 begin = 0, end = 0;
};
cudaError_t launch_costs(rl::dev::TaskView task, Metric metric, lifted::Parents parents, lifted::Views views,
                         lifted::Labels labels, const f64* parent_g, u64 rows, f64* next_g,
                         u32* error, cudaStream_t stream);
/// out[i] = the state metric (metric.kind 2) of device row i [atom words | doubles]; NaN where it is undefined.
cudaError_t launch_metric(rl::dev::TaskView task, Metric metric, const u64* rows, u64 stride, u32 words, u64 n,
                          f64* out, cudaStream_t stream);
/// Converts rows between the CPU encoding and the device's doubles. Atom widths may differ; missing atom words are zero.
cudaError_t launch_convert(rl::dev::TaskView task, const u64* src, u64 src_stride, u32 src_words,
                           u64* dst, u64 dst_stride, u32 dst_words, u64 rows, bool to_device, cudaStream_t stream);

// Rows of several instances of a task table (lifted::Multi: the instances' views, the instance of each row, the
// matcher of each instance's schemas). Device rows are [parents.words atom words | one double per slot], the slots of
// the widest instance; an instance reads and writes its own slots.

/// The successors of every (row, schema) of m.ow into counts[row * count_stride + schema] (entries of other rows are
/// not written; schemas that never apply count 0). *error is set where a value of i32 storage is not an int32.
cudaError_t launch_count_multi(const lifted::Multi& m, lifted::Parents parents, lifted::Views views, bool witness,
                               bool canonical, u32* counts, u64 count_stride, u32* error, cudaStream_t stream);
/// Labels and successor rows [atoms | the doubles] of the rows of m.ow, at offsets[row * S + schema], as launch_write.
cudaError_t launch_write_multi(const lifted::Multi& m, lifted::Parents parents, lifted::Views views, bool witness,
                               bool canonical, const u32* offsets, lifted::Labels labels, lifted::SuccessorRows out,
                               u32 atoms, u32* error, cudaStream_t stream);
/// launch_convert of rows of several instances: row i by the slots of instance ids[i]; a row without an instance is
/// zero, and so are the words of dst past the instance's.
cudaError_t launch_convert_multi(const rl::dev::TaskView* views, u32 instances, const i32* ids, const u64* src,
                                 u64 src_stride, u32 src_words, u64* dst, u64 dst_stride, u32 dst_words, u64 rows,
                                 bool to_device, cudaStream_t stream);
/// flags[i] = whether device row i [atom words | doubles], with its derived words, satisfies the goal of instance
/// ids[i]; rows without an instance are not written, and none where *live (may be null) is 0.
cudaError_t launch_goals_multi(const rl::dev::TaskView* views, u32 instances, const i32* ids, const u64* states,
                               u64 stride, u32 words, u64 rows, const u64* derived, u32 derived_words, u8* flags,
                               const u32* live, cudaStream_t stream);
/// The moves of an environment step over rows of several instances (cuda/env.hpp): of each row li with a picked
/// schema (schema[li] not k_none), the successor number rank[li] of that schema in the order the CPU lists the schema's
/// successors. The successor replaces the row in `parents` (the device's format) and, in the CPU encoding, in
/// `states`; its label goes to out_schema and out_binding.
struct Pick
{
    lifted::Multi m;            // views, inst (the instance of each row), fc_of, ow (no launch order)
    lifted::Parents parents;    // the rows to move, [atom words | one double per slot]
    lifted::Views views;        // of the rows before the move
    const u32* schema = nullptr;  // [rows]: the picked schema (k_none: the row stays)
    const u32* rank = nullptr;    // [rows]: the successor's number among that schema's
    // the successor counts of the rows before the move, counts[li * count_stride + schema]: how a row's successors are
    // searched in the sorted order (the results do not depend on them)
    const u32* counts = nullptr;
    u64 count_stride = 0;
    bool witness = false, canonical = true;
    u64* states = nullptr;        // [rows, row_words]: atom words, then numeric words
    u32 row_words = 0;
    i32* out_schema = nullptr;    // [rows] or null; rows that stay are not written
    i32* out_binding = nullptr;   // [rows, label_width] or null; -1 past the schema's arity
    u32 label_width = 0;
    // the costs of the moves (null cost: none): of the schemas with dynamic[k * m.num_schemas + schema] from the
    // instance's metric over the two rows, of the others by the instance's program at the label
    f32* cost = nullptr;
    const u8* dynamic = nullptr;
    const Metric* metrics = nullptr;  // [instances]
    const costs::Program* programs = nullptr;
    u32* words_needed = nullptr;  // the atom words of a successor wider than the rows' (atomic max)
    u32* error = nullptr;         // bit 2: a pick found no successor (counts that are not the row's)
    u32* numeric_error = nullptr;  // a value of i32 storage that is not an int32
};
cudaError_t launch_pick_multi(const Pick& pick, cudaStream_t stream);
/// What the label-mode step over rows with numeric values adds to envk::LabelStep, whose `words` are then the atom
/// words of rows of row_words words and whose `views` are the instances' of the table.
struct LabelNumeric
{
    u32 ow = 1;               // the launch moves the rows of instances of this object-bitset width class (1..8)
    u32 row_words = 0;        // atom words, then numeric words
    lifted::Views views;      // of the rows before the move, which conditional effects read (data null: none does)
    f32* cost = nullptr;      // [rows] (null: none): the costs of the moves, as in Pick
    const u8* dynamic = nullptr;
    u32 num_schemas = 0;      // the columns of dynamic
    const Metric* metrics = nullptr;
    const costs::Program* programs = nullptr;
    u32* numeric_error = nullptr;  // a value of i32 storage that is not an int32
};
/// envk::launch_label_step over rows with numeric values: a row moves where its label's action applies, the numeric
/// preconditions and the rules of the numeric effects included.
cudaError_t launch_label_step(const envk::LabelStep& step, const LabelNumeric& numeric, cudaStream_t stream);
/// The status word of an expansion with a successor value that is not an int32 (*error): bits 1 and 2, and *live = 0
/// (the batch writes nothing). A batch that is invalid already (bit 1) keeps its status.
cudaError_t launch_status(const u32* error, u32* live, u32* status, cudaStream_t stream);
}  // namespace mymyr::cuda::numeric
