// mymyr._core._rl_rows: functions of state rows on the host (rl/row_goals.hpp), for the public functions of
// mymyr/rl/_rows.py. States are State objects or host arrays of any framework; the outputs are in their framework.

#include "arrays.hpp"
#include "py_pool.hpp"
#include "py_rows.hpp"
#include "py_table.hpp"

#include "mymyr/rl/row_goals.hpp"

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include <algorithm>
#include <memory>
#include <string>

namespace mymyr::python
{
using namespace nb::literals;

namespace
{
using PoolArg = Arg<PyPool>;
using ArrayOut = Arg<ann::Any>;
using GoalsArg = Arg<nb::typed<nb::tuple, ann::ArrayLike, ann::ArrayLike>>;

/// The masks (goal_pos, goal_neg) of a call; None: the instances' goals.
struct Goals
{
    StateBatch pos, neg;
    rl::RowGoalMasks masks;
    bool given = false;

    explicit Goals(nb::handle goals)
    {
        if (goals.is_none())
            return;
        if (!nb::isinstance<nb::sequence>(goals) || nb::isinstance<nb::str>(goals) || nb::len(goals) != 2)
            throw nb::value_error("mymyr: goals must be a pair (goal_pos, goal_neg) of masks over the fluent atoms");
        pos = import_states(nb::borrow(goals)[0], 0);
        neg = import_states(nb::borrow(goals)[1], 0);
        masks = {pos.view, neg.view};
        given = true;
    }
    [[nodiscard]] const rl::RowGoalMasks* ptr() const noexcept { return given ? &masks : nullptr; }
};

enum class What
{
    Holds,
    Count,
    Status
};

ArrayOut row_goals(What what, const char* name, nb::handle table, nb::handle states, nb::handle task_ids,
                   nb::handle goals_in, nb::handle pool)
{
    const SuiteRef ref = suite_of(table);
    const StateBatch in = import_table_states(states, *ref.suite);
    const TaskIds ids(task_ids, in, *ref.suite, what == What::Status ? TaskIdRange::Any : TaskIdRange::Padded);
    const Goals goals(goals_in);
    PyPool* p = pool_arg(pool);
    const u64 N = in.view.rows;
    auto block = Block::make(std::max<u64>(N, 1) * (what == What::Count ? sizeof(i32) : 1));
    rl::RowGoalOutputs out;
    if (what == What::Count)
        out.count = reinterpret_cast<i32*>(block->data());
    else
        (what == What::Holds ? out.holds : out.status) = reinterpret_cast<u8*>(block->data());
    {
        nb::gil_scoped_release release;
        rl::row_goals(*ref.suite, in.view, ids.ptr, goals.ptr(), out,
                      what == What::Status ? rl::Invalid::Mark : rl::Invalid::Throw, p ? p->pool.get() : nullptr, name);
    }
    using rl::DType;
    const DType dtype = what == What::Holds ? DType::Bool : what == What::Count ? DType::I32 : DType::U8;
    return row_array(std::move(block), dtype, {static_cast<i64>(N)}, in);
}
}  // namespace

void bind_rl_rows(nb::module_& parent)
{
    nb::module_ m = parent.def_submodule("_rl_rows", "Functions of state rows on the host (use mymyr.rl).");
    m.def(
        "is_goal",
        [](SuiteArg table, StatesLike states, TaskIdsArg task_ids, GoalsArg goals, PoolArg pool)
        { return row_goals(What::Holds, "is_goal", table, states, task_ids, goals, pool); },
        "table"_a, "states"_a, "task_ids"_a.none() = nb::none(), "goals"_a.none() = nb::none(),
        "pool"_a.none() = nb::none(), "mymyr.rl.is_goal of host rows.");
    m.def(
        "num_unsatisfied_goals",
        [](SuiteArg table, StatesLike states, TaskIdsArg task_ids, GoalsArg goals, PoolArg pool)
        { return row_goals(What::Count, "num_unsatisfied_goals", table, states, task_ids, goals, pool); },
        "table"_a, "states"_a, "task_ids"_a.none() = nb::none(), "goals"_a.none() = nb::none(),
        "pool"_a.none() = nb::none(), "mymyr.rl.num_unsatisfied_goals of host rows.");
    m.def(
        "row_status",
        [](SuiteArg table, StatesLike states, TaskIdsArg task_ids, GoalsArg goals)
        { return row_goals(What::Status, "row_status", table, states, task_ids, goals, nb::none()); },
        "table"_a, "states"_a, "task_ids"_a.none() = nb::none(), "goals"_a.none() = nb::none(),
        "mymyr.rl.row_status of host rows.");
}
}  // namespace mymyr::python
