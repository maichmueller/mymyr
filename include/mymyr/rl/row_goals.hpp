#pragma once
// Goals of state rows on the host: whether each row satisfies its goal, how many parts of the goal do not hold (the
// goal count, Successors::unsatisfied_goals), and the status of each row (rl/row_status.hpp).

#include "mymyr/core/thread_pool.hpp"
#include "mymyr/rl/expand.hpp"
#include "mymyr/rl/row_status.hpp"
#include "mymyr/rl/task_suite.hpp"

namespace mymyr::rl
{
/// Goals given per row: masks over the fluent slots, atoms that must hold (pos) and atoms that must not (neg). Both
/// have the same shape, with one row per state or one for all of them. They may be wider or narrower than the states:
/// missing words are zero, and a bit past the instance's slots is invalid.
struct RowGoalMasks
{
    StateBatchView pos, neg;
};

/// The outputs of row_goals, [rows] each; a null array is not written.
struct RowGoalOutputs
{
    u8* holds = nullptr;   // 1: the row satisfies its goal; 0 for an invalid row
    i32* count = nullptr;  // the parts of the goal that do not hold; -1 for an invalid row
    u8* status = nullptr;  // RowStatus bits; 0 for a valid row
};

/// Throws std::invalid_argument for the arrays of a batch of states with the wrong shapes, for several instances
/// without task ids and for the first invalid row (rl/row_status.hpp) that is no padding row, a row with task id -1.
/// `what` names the call in the messages.
void check_rows(const TaskSuite& suite, StateBatchView in, const i32* task_ids, const char* what);

/// The goals of a batch of states: row i under the goal of instance task_ids[i] (null: a suite of one instance), or
/// under its masks alone where `goals` is given, which then replace the whole instance goal. A row with task id -1 is
/// padding: it gets the values of an invalid row. Other invalid rows throw std::invalid_argument, before anything is
/// written, or get those values too (`invalid`). Throws std::invalid_argument for arrays of the wrong shapes; `what`
/// names the call in the messages. With `pool`, its members share the rows.
void row_goals(const TaskSuite& suite, StateBatchView in, const i32* task_ids, const RowGoalMasks* goals,
               const RowGoalOutputs& out, Invalid invalid = Invalid::Throw, ThreadPool* pool = nullptr,
               const char* what = "is_goal");
inline void row_goals(const TaskTable& table, StateBatchView in, const i32* task_ids, const RowGoalMasks* goals,
                      const RowGoalOutputs& out, Invalid invalid = Invalid::Throw, ThreadPool* pool = nullptr,
                      const char* what = "is_goal")
{
    row_goals(*TaskSuite::of(table), in, task_ids, goals, out, invalid, pool, what);
}
}  // namespace mymyr::rl
