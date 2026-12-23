#pragma once
// The rows of a batch over a table as arguments of the bindings: the states, the task id of each row, and the arrays
// that a call returns for them.

#include "arrays.hpp"
#include "py_table.hpp"
#include "py_task.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace mymyr::python
{
/// Output framework and word encoding: the input's, unless a framework is named.
[[nodiscard]] inline std::pair<Framework, WordEncoding> output_kind(const StateBatch& in, nb::handle framework,
                                                                    bool from_array)
{
    if (!framework.is_none())
    {
        const Framework fw = parse_framework(framework, nb::none());
        // another framework gets its own word encoding; "dlpack" is framework-neutral and keeps the input's
        if (!from_array || (fw != in.fw && fw != Framework::DLPack))
            return {fw, default_words(fw)};
        return {fw, in.enc};
    }
    if (!from_array)
        return {Framework::Numpy, default_words(Framework::Numpy)};
    return {in.fw, in.enc};
}

/// The rows of a batch over a suite: [N, W + NN] (States packed at the widest of their tasks' words).
template<class Table>
[[nodiscard]] StateBatch import_table_states(nb::handle states, const Table& t)
{
    return import_rows(states, packed_words(states), t.numeric_words());
}

/// The task ids of a batch (see import_task_ids) with what keeps them alive.
struct TaskIds
{
    const i32* ptr = nullptr;
    std::vector<i32> copy;
    std::shared_ptr<void> keep;
    template<class Table>
    TaskIds(nb::handle obj, u64 rows, const Table& t, TaskIdRange range = TaskIdRange::Instances)
    {
        ptr = import_task_ids(obj, rows, t.size(), copy, keep, "task_ids", t.noun(), range);
    }
    /// The ids of `batch` (read in place or converted), checked against the suite as `range` says, and its States
    /// against the instance of their row: ValueError for a State of another task.
    template<class Table>
    TaskIds(nb::handle obj, const StateBatch& batch, const Table& t, TaskIdRange range = TaskIdRange::Instances)
        : TaskIds(obj, batch.view.rows, t, range)
    {
        if (batch.owners.empty() || (!ptr && t.size() > 1))
            return;  // arrays: the caller's encoding; no ids for a suite of several: the call reports it
        if (range == TaskIdRange::Instances)
            t.check_task_ids(ptr, batch.view.rows);
        for (u64 i = 0; i < batch.owners.size(); ++i)
        {
            const u32 g = ptr ? static_cast<u32>(ptr[i]) : 0;
            if (g >= t.size() || batch.owners[i] == t.task(g)->uid())
                continue;  // an id of no instance: a padding row, or the call reports it
            const std::string which = batch.single ? std::string("the state") : "state " + std::to_string(i);
            const std::string message =
                t.size() == 1 ? "mymyr: " + which + " belongs to another task"
                              : "mymyr: " + which + " is not a state of instance " + std::to_string(g) + " of the " +
                                    t.noun() + " (its task id)";
            throw nb::value_error(message.c_str());
        }
    }
    TaskIds(const TaskIds&) = delete;
    TaskIds& operator=(const TaskIds&) = delete;
};

/// ValueError unless masks over the fluent slots decide the goal of every instance (Instance::goal_undecided).
inline void check_goal_masks(const rl::TaskSuite& s)
{
    for (u32 g = 0; g < s.size(); ++g)
        if (const std::string& why = s.instance(g).goal_undecided; !why.empty())
            throw nb::value_error(("mymyr: the goal of instance " + std::to_string(g) + " has " + why +
                                   "; a mask test cannot decide it (rl.is_goal does; encoding.goal_masks makes goal "
                                   "inputs of encoders)")
                                      .c_str());
}

/// An array of a batch's rows in the framework of the states (NumPy for State objects).
[[nodiscard]] inline Arg<ann::Any> row_array(std::shared_ptr<Block> block, rl::DType dtype, std::vector<i64> shape,
                                             const StateBatch& in)
{
    const Framework fw = in.packed ? Framework::Numpy : in.fw;
    const void* data = block->data();
    ArraySpec s{std::move(block), data, dtype, std::move(shape), {}, false, false};
    return Arg<ann::Any>(export_array(std::move(s), fw, default_words(fw)));
}
}  // namespace mymyr::python
