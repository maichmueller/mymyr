#pragma once
// Action masks and label applicability over state rows, without enumerating ground actions.

#include "mymyr/rl/expand.hpp"

namespace mymyr::rl
{
/// Applicable actions [N, suite.max_actions()]: the columns are each row's domain's actions (its schemas, and of a
/// probabilistic task only the first of each action's outcomes: TaskTable::num_actions). Padding is zero.
void schema_masks(const TaskSuite& suite, StateBatchView rows, const i32* task_ids, u8* out,
                  ThreadPool* pool = nullptr);

/// Objects extending each prefix to an applicable full binding [N, num_objects]. Prefix rows have stride entries;
/// stride >= depth, num_objects >= suite.max_objects(). Invalid schemas, prefix objects and depths yield zero rows.
void parameter_masks(const TaskSuite& suite, StateBatchView rows, const i32* task_ids, const i32* schema,
                     const i32* prefix, u32 stride, u32 depth, u8* out, u32 num_objects, ThreadPool* pool = nullptr);

/// Throws std::invalid_argument when `depth` is not below the arity of some row's valid schema, which the callers of
/// parameter_masks refuse (it yields zero rows there), and for task ids outside the suite. Reads host memory.
void check_mask_depth(const TaskSuite& suite, const i32* task_ids, u64 rows, const i32* schema, u32 depth);

/// Full-label applicability [N]. Binding rows have label_width entries, at least each selected schema's arity;
/// narrower rows throw std::invalid_argument. Invalid schemas and objects yield false. Entries past the arity
/// are padding and ignored.
void is_applicable(const TaskSuite& suite, StateBatchView rows, const i32* task_ids, const i32* schema,
                   const i32* binding, u32 label_width, u8* out, ThreadPool* pool = nullptr);
}  // namespace mymyr::rl
